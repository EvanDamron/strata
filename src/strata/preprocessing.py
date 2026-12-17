"""Inputs of the Strata models, exactly as the thesis evaluation prepared them.

CT (all CT models; COLIPRI's released preprocessing):
  HU clipped to [-1024, 3071] (so out-of-field padding cannot bleed into interpolation),
  reoriented exactly to RAS, resampled linearly to 2 mm isotropic. Model intensities: HU
  clipped to [-1000, 1000] and scaled to [-1, 1]. Inputs are 192^3 voxels (384 mm):
    * single centered crop (`ct_center_crop`, the image vector of the VL models): the
      volume center-cropped/padded to 192^3 (TorchIO CropOrPad convention), padding with
      the volume's minimum intensity after the [-1000, 1000] clip;
    * tiles (`ct_tiles`, the dense token readout): overlapping 192^3 tiles at stride 96
      covering the bounding box of the body mask, padded with -1000 HU; tokens are merged
      onto one grid, each position taken from the tile where it is most central.

MR (MR models; one series at a time, at its full extent, no crop):
  reoriented exactly to RAS; the coarsest axis (the slice axis) keeps its native spacing dz,
  the other two are resampled linearly to 1 mm, and the axes are permuted so the slice axis
  is last. Intensities: clipped to the 0.5 / 99.5 percentiles of the non-zero voxels and
  z-scored with their mean and standard deviation. Tokens are 16 x 16 mm in-plane and
  pz = 2^round(log2(16 / dz)) slices deep (clamped to [1, 32]); each axis is padded at its
  far end to a whole token with the normalized value of intensity 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from . import geometry as geo

# CT
CT_SPACING = (2.0, 2.0, 2.0)
CT_WINDOW = (-1000.0, 1000.0)
CT_TILE = 192
CT_STRIDE = 96
CT_PATCH = 8
# MR
MR_INPLANE_MM = 1.0
MR_PATCH = 16
MR_Z_PATCHES = (1, 2, 4, 8, 16, 32)
MR_REF_MM = 16.0

FG_MIN_FRACTION = 0.25   # tokens kept for classification: at least 1/4 body (CT) / non-zero (MR)


@dataclass
class Volume:
    """One image volume: ``array`` float32 (HU for CT), ``affine`` voxel -> RAS mm.

    ``thick_axis``: set to 2 for an MR series that is already in the models' geometry
    (RAS-permuted, 1 mm in-plane, native slice spacing on the last axis), which is then used
    as is."""

    array: np.ndarray
    affine: np.ndarray
    thick_axis: int | None = None


def load_nifti(path) -> Volume:
    """A NIfTI file as a `Volume` (header intensity scaling applied; for CT the result
    must be in Hounsfield units)."""
    import nibabel as nib

    img = nib.load(str(path))
    return Volume(np.asarray(img.dataobj, dtype=np.float32), np.asarray(img.affine, np.float64))


def from_array(array, spacing, orientation: str = "RAS") -> Volume:
    """A `Volume` from an array, its voxel spacing (mm, per array axis) and the anatomical
    direction each array axis increases towards (e.g. "LPS" for DICOM-ordered arrays)."""
    array = np.asarray(array, np.float32)
    return Volume(array, geo.affine_from_code(orientation, spacing, array.shape))


def as_volume(x) -> Volume:
    if isinstance(x, Volume):
        return x
    if isinstance(x, (str, bytes)) or hasattr(x, "__fspath__"):
        return load_nifti(x)
    raise TypeError("expected a Volume or a NIfTI path; build arrays with strata.from_array")


# --- CT ----------------------------------------------------------------------------------
def ct_resample(volume, device=None):
    """CT volume -> (HU tensor on the 2 mm RAS grid, its affine)."""
    v = as_volume(volume)
    arr = geo.clip_hu(np.asarray(v.array, np.float32))
    arr, aff = geo.reorient(arr, v.affine, "RAS")
    x = torch.as_tensor(np.ascontiguousarray(arr), device=device)
    x, aff = geo.resample_to_spacing(x, aff, CT_SPACING)
    return x.to(torch.float32), aff


def ct_normalize(hu):
    return geo.normalize_hu(hu, *CT_WINDOW, -1.0, 1.0)


def ct_center_crop(values: torch.Tensor, affine: np.ndarray):
    """The single centered 192^3 input ``[1, 1, 192, 192, 192]`` and its affine."""
    fill = float(values.clamp(*CT_WINDOW).min())
    x, aff = geo.center_crop_or_pad(values, affine, CT_TILE, fill=fill)
    return ct_normalize(x)[None, None], aff


def ct_body_mask(values) -> np.ndarray:
    return geo.body_mask(values, axial_axis=2)


def ct_tiles(values: torch.Tensor, body: np.ndarray) -> np.ndarray:
    """Tile origins ``[n, 3]`` (voxels of the 2 mm grid) covering the body's bounding box."""
    return geo.tile_origins(values.shape, body, CT_TILE, CT_STRIDE)


# --- MR ----------------------------------------------------------------------------------
def mr_z_patch(dz: float) -> int:
    pz = 2 ** round(math.log2(MR_REF_MM / float(dz)))
    return max(min(int(pz), MR_Z_PATCHES[-1]), MR_Z_PATCHES[0])


def mr_prepare(volume):
    """MR series -> (float32 array in RAS-permuted axes with the slice axis last, affine,
    slice spacing dz)."""
    v = as_volume(volume)
    arr = np.asarray(v.array, np.float32)
    if v.thick_axis is not None:
        if v.thick_axis != 2:
            raise ValueError(f"thick_axis must be 2 (the last axis), got {v.thick_axis}")
        aff = np.asarray(v.affine, np.float64)
        return arr, aff, float(geo.voxel_spacing(aff)[2])
    ras, aff = geo.reorient_to_ras(arr, v.affine)
    sp = geo.voxel_spacing(aff)
    thick = int(np.argmax(sp))
    dz = float(sp[thick])
    target = [MR_INPLANE_MM] * 3
    target[thick] = dz
    vals = ras
    if not np.allclose(sp, target):
        vals, aff = geo.resample_to_spacing(ras, aff, target)
    code = "".join(c for i, c in enumerate("RAS") if i != thick) + "RAS"[thick]
    vals, aff = geo.reorient(vals, aff, code)
    return vals, aff, dz


def mr_normalize(vals: np.ndarray):
    """-> (normalized image, normalized value of intensity 0, non-zero mask)."""
    nonzero = np.abs(vals) > 0
    v = vals[nonzero] if nonzero.any() else vals.ravel()
    p005, p995 = np.percentile(v, [0.5, 99.5])
    mean, std = float(v.mean()), max(float(v.std()), 1e-6)
    img = (np.clip(vals, p005, p995) - mean) / std
    bg = (float(np.clip(0.0, p005, p995)) - mean) / std
    return img.astype(np.float32), bg, nonzero


@dataclass
class MRInput:
    image: np.ndarray        # [X, Y, Z] normalized, padded to whole tokens
    pz: int                  # slice-axis patch depth
    dz: float                # slice spacing (mm)
    grid: tuple              # token grid
    affine: np.ndarray       # voxel -> RAS mm of `image`
    nonzero_fraction: np.ndarray   # per token


def mr_input(volume) -> MRInput:
    vals, aff, dz = mr_prepare(volume)
    img, bg, nonzero = mr_normalize(vals)
    pz = mr_z_patch(dz)
    patch = (MR_PATCH, MR_PATCH, pz)
    shape = [int(math.ceil(n / p) * p) for n, p in zip(img.shape, patch)]
    img, _ = geo.extract_tile(img, aff, (0, 0, 0), shape, fill=bg)
    nonzero, _ = geo.extract_tile(nonzero, aff, (0, 0, 0), shape, fill=False)
    grid = tuple(s // p for s, p in zip(shape, patch))
    return MRInput(img, pz, dz, grid, aff, geo.token_fraction(nonzero, patch))
