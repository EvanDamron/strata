"""Volume geometry: orientation, resampling, crops, tiles, body mask.

Conventions: an affine maps a voxel index ``(i, j, k, 1)`` to RAS millimeters at the voxel
center (NIfTI world space). Orientation codes name, per array axis, the anatomical direction
its index increases towards ("LPS": axis 0 runs towards Left, ...); "RAS" is canonical.

Everything here follows the thesis evaluation code exactly, including its resampler:
separable linear interpolation without anti-aliasing onto a grid of exactly the target
spacing that keeps the physical center, edge values past the outermost voxel centers.
"""
from __future__ import annotations

import numpy as np
import torch

RAS = "RAS"
_OPPOSITE = {"R": "L", "A": "P", "S": "I", "L": "R", "P": "A", "I": "S"}
HU_MIN, HU_MAX = -1024.0, 3071.0
BODY_HU = -500.0


# --- orientation -----------------------------------------------------------------------
def code_to_transform(code: str):
    """Axis code -> ``(perm, flips)``: stored axis ``perm[r]`` becomes RAS axis ``r``,
    reversed if ``flips[r]``."""
    code = code.upper()
    if len(code) != 3 or not set(code) <= set("RLAPSI"):
        raise ValueError(f"bad orientation code {code!r}")
    perm, flips = [], []
    for want in RAS:
        hits = [(a, int(c != want)) for a, c in enumerate(code) if c in (want, _OPPOSITE[want])]
        if len(hits) != 1:
            raise ValueError(f"code {code!r} does not name exactly one {want}/{_OPPOSITE[want]} axis")
        perm.append(hits[0][0])
        flips.append(hits[0][1])
    return tuple(perm), tuple(flips)


def to_ras(array: np.ndarray, code: str) -> np.ndarray:
    perm, flips = code_to_transform(code)
    out = np.transpose(array, perm)
    for ax, fl in enumerate(flips):
        if fl:
            out = np.flip(out, axis=ax)
    return np.ascontiguousarray(out)


def from_ras(array: np.ndarray, code: str) -> np.ndarray:
    perm, flips = code_to_transform(code)
    out = array
    for ax, fl in enumerate(flips):
        if fl:
            out = np.flip(out, axis=ax)
    return np.ascontiguousarray(np.transpose(out, np.argsort(perm)))


def affine_from_code(code: str, spacing, shape) -> np.ndarray:
    """Affine of an array whose axes are named by ``code``, with ``spacing`` and ``shape``
    in array axis order; the array center maps to RAS (0, 0, 0)."""
    perm, flips = code_to_transform(code)
    spacing = np.broadcast_to(np.asarray(spacing, float), (3,))
    lin = np.zeros((3, 3))
    for r, (a, fl) in enumerate(zip(perm, flips)):
        lin[r, a] = (-1.0 if fl else 1.0) * float(spacing[a])
    aff = np.eye(4)
    aff[:3, :3] = lin
    aff[:3, 3] = -lin @ ((np.asarray(shape, float) - 1.0) / 2.0)
    return aff


def code_from_affine(affine: np.ndarray) -> str:
    """Closest axis code of an affine (nibabel ``io_orientation``, the rule of
    ``nib.as_closest_canonical``)."""
    from nibabel.orientations import io_orientation

    ornt = io_orientation(np.asarray(affine, float))
    if np.isnan(ornt).any():
        raise ValueError(f"affine has a degenerate axis: {np.asarray(affine)[:3, :3]}")
    code = "".join(RAS[int(r)] if f > 0 else _OPPOSITE[RAS[int(r)]] for r, f in ornt)
    code_to_transform(code)
    return code


def reorient_to_ras(array, affine: np.ndarray):
    """Exact permute/flip into RAS axis order; returns (array, affine)."""
    array = np.asarray(array)
    affine = np.asarray(affine, float)
    code = code_from_affine(affine)
    perm, flips = code_to_transform(code)
    m = np.zeros((4, 4))
    m[3, 3] = 1.0
    for r, (a, fl) in enumerate(zip(perm, flips)):
        m[a, r] = -1.0 if fl else 1.0
        m[a, 3] = array.shape[a] - 1.0 if fl else 0.0
    return to_ras(array, code), affine @ m


def reorient(array, affine: np.ndarray, code: str):
    """Exact permute/flip of ``array`` into axis code ``code``; returns (array, affine)."""
    ras, aff = reorient_to_ras(array, affine)
    out = from_ras(ras, code)
    perm, flips = code_to_transform(code)
    m = np.zeros((4, 4))
    m[3, 3] = 1.0
    for r, (a, fl) in enumerate(zip(perm, flips)):
        m[r, a] = -1.0 if fl else 1.0
        m[r, 3] = ras.shape[r] - 1.0 if fl else 0.0
    return out, aff @ m


def voxel_spacing(affine: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(affine, float)[:3, :3], axis=0)


# --- resampling ------------------------------------------------------------------------
def _interp_axis(x: torch.Tensor, axis: int, n_out: int, start: float, step: float) -> torch.Tensor:
    n = x.shape[axis]
    u = start + step * torch.arange(n_out, dtype=torch.float64, device=x.device)
    u = u.clamp(0.0, n - 1.0)
    if n == 1:
        return x.index_select(axis, torch.floor(u + 0.5).long().clamp(max=n - 1))
    i0 = torch.floor(u).long().clamp(max=n - 2)
    w = (u - i0).to(x.dtype)
    shape = [1] * x.ndim
    shape[axis] = n_out
    w = w.reshape(shape)
    a = x.index_select(axis, i0)
    b = x.index_select(axis, i0 + 1)
    return a + (b - a) * w


def resample_to_spacing(array, affine: np.ndarray, spacing):
    """Linear resampling to ``spacing`` mm per axis, keeping the physical center; output
    shape ``round(n * s / t)``. Numpy in -> numpy out; tensor in -> tensor out (same
    device). Returns (array, affine)."""
    is_np = not torch.is_tensor(array)
    x = torch.as_tensor(np.asarray(array) if is_np else array).to(dtype=torch.float32)
    affine = np.asarray(affine, float)
    src = voxel_spacing(affine)
    dst = np.broadcast_to(np.asarray(spacing, float), (3,))
    m = np.eye(4)
    for ax in range(3):
        n = x.shape[ax]
        n_out = max(1, int(np.floor(n * src[ax] / dst[ax] + 0.5)))
        step = dst[ax] / src[ax]
        start = (n - 1) / 2.0 - (n_out - 1) / 2.0 * step
        x = _interp_axis(x, ax, n_out, start, step)
        m[ax, ax], m[ax, 3] = step, start
    x = x.contiguous()
    return (x.cpu().numpy() if is_np else x), affine @ m


# --- intensities -----------------------------------------------------------------------
def clip_hu(hu, lo: float = HU_MIN, hi: float = HU_MAX):
    return hu.clamp(lo, hi) if torch.is_tensor(hu) else np.clip(hu, lo, hi)


def normalize_hu(hu, lo: float, hi: float, out_min: float = -1.0, out_max: float = 1.0):
    """Clip to ``[lo, hi]`` and map linearly onto ``[out_min, out_max]``."""
    return (clip_hu(hu, lo, hi) - lo) * ((out_max - out_min) / (hi - lo)) + out_min


# --- body mask and token coverage ------------------------------------------------------
def body_mask(hu, threshold: float = BODY_HU, axial_axis: int = 2) -> np.ndarray:
    """CT body mask: HU > -500, largest 6-connected 3D component, holes filled per axial
    slice (restores aerated lung without closing the airway through the volume)."""
    from scipy import ndimage

    hu = hu.detach().cpu().numpy() if torch.is_tensor(hu) else np.asarray(hu)
    labels, n = ndimage.label(hu > threshold)
    if n == 0:
        return np.zeros(hu.shape, bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = labels == int(np.argmax(sizes))
    mask = np.moveaxis(mask, axial_axis, 0)
    for s in range(mask.shape[0]):
        mask[s] = ndimage.binary_fill_holes(mask[s])
    return np.moveaxis(mask, 0, axial_axis)


def token_fraction(mask, patch) -> np.ndarray:
    """Fraction of each token's voxels inside ``mask`` (shape a multiple of ``patch``)."""
    mask = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
    p = tuple(int(v) for v in patch)
    if any(s % q for s, q in zip(mask.shape, p)):
        raise ValueError(f"mask shape {mask.shape} is not a multiple of patch {p}")
    g = [s // q for s, q in zip(mask.shape, p)]
    return mask.astype(np.float32).reshape(g[0], p[0], g[1], p[1], g[2], p[2]).mean(axis=(1, 3, 5))


def token_affine(affine: np.ndarray, patch) -> np.ndarray:
    """Token (i, j, k) -> RAS mm of the token center, for tokens tiling from voxel 0."""
    p = np.asarray(patch, float)
    m = np.eye(4)
    m[:3, :3] = np.diag(p)
    m[:3, 3] = (p - 1.0) / 2.0
    return np.asarray(affine, float) @ m


# --- crops, pads and tiles -------------------------------------------------------------
def _translate(offset) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = np.asarray(offset, float)
    return m


def extract_tile(array, affine: np.ndarray, origin, shape, fill: float):
    """The ``shape`` box starting at voxel ``origin`` (may lie partly outside the array;
    the missing part is ``fill``). Numpy or torch in, same type out; returns (tile, affine)."""
    shape = tuple(int(s) for s in shape)
    origin = [int(o) for o in origin]
    if torch.is_tensor(array):
        out = torch.full(shape, fill, dtype=array.dtype, device=array.device)
    else:
        out = np.full(shape, fill, dtype=np.asarray(array).dtype)
    src, dst = [], []
    for n, o, t in zip(array.shape, origin, shape):
        lo, hi = max(o, 0), min(o + t, n)
        if hi <= lo:
            return out, np.asarray(affine, float) @ _translate(origin)
        src.append(slice(lo, hi))
        dst.append(slice(lo - o, hi - o))
    out[tuple(dst)] = array[tuple(src)]
    return out, np.asarray(affine, float) @ _translate(origin)


def centered_origin(n: int, t: int) -> int:
    """Start of a centered crop (n >= t) or pad (n < t) of ``n`` voxels to ``t``, with the
    odd voxel at the start (TorchIO ``CropOrPad``, as COLIPRI's processor)."""
    d = abs(int(n) - int(t))
    k = (d + 1) // 2
    return k if n >= t else -k


def center_crop_or_pad(array, affine: np.ndarray, shape, fill: float):
    shape = tuple(int(s) for s in np.broadcast_to(np.asarray(shape), (3,)))
    origin = [centered_origin(n, t) for n, t in zip(array.shape, shape)]
    return extract_tile(array, affine, origin, shape, fill)


def mask_bbox(mask):
    idx = np.argwhere(np.asarray(mask))
    if idx.size == 0:
        raise ValueError("empty mask has no bounding box")
    return idx.min(axis=0), idx.max(axis=0) + 1


def _axis_origins(n: int, lo: int, hi: int, t: int, s: int) -> list[int]:
    span = hi - lo
    if span <= t:
        c = centered_origin(n, t)
        if c > lo:
            c = lo
        elif c + t < hi:
            c = hi - t
        return [c]
    k = int(np.ceil((span - t) / s)) + 1
    start = lo - (t + (k - 1) * s - span) // 2
    return [start + i * s for i in range(k)]


def tile_origins(shape, fg, tile, stride) -> np.ndarray:
    """Origins ``[n, 3]`` of overlapping tiles covering the bounding box of ``fg`` (the whole
    array if ``fg`` is empty): along an axis whose box fits one tile, the centered crop
    shifted to contain the box; otherwise the fewest tiles at ``stride``, centered on it."""
    tile = np.broadcast_to(np.asarray(tile, int), (3,))
    stride = np.broadcast_to(np.asarray(stride, int), (3,))
    if fg is not None and np.asarray(fg).any():
        lo, hi = mask_bbox(fg)
    else:
        lo, hi = np.zeros(3, int), np.asarray(shape, int)
    per_axis = [_axis_origins(int(n), int(a), int(b), int(t), int(s))
                for n, a, b, t, s in zip(shape, lo, hi, tile, stride)]
    grids = np.meshgrid(*per_axis, indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=1).astype(np.int64)


def centrality(grid) -> np.ndarray:
    """Per token of a tile: distance (in tokens) from its center to the nearest tile face."""
    axes = [np.minimum(np.arange(g) + 0.5, g - np.arange(g) - 0.5) for g in grid]
    a, b, c = np.meshgrid(*axes, indexing="ij")
    return np.minimum(np.minimum(a, b), c)
