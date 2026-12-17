"""Primus-M, the 3D ViT image encoder of every Strata model, reduced to inference.

Ported, with modifications, from two Apache-2.0 projects (notices and license text in
THIRD_PARTY_LICENSES next to this file):

* dynamic-network-architectures 0.4.4 (Primus, Eva; DKFZ, Division of Medical Image
  Computing): the patch-embedding stem, the encoder layout and the rotary table setup;
* timm 1.0.22 (EvaBlock, EvaAttention, SwiGLU, rotary embeddings; Ross Wightman):
  the transformer block, attention, MLP and the rotary math.

Only what the released models run is kept (no decoder, no dropout, no masking, no
absolute position embedding), and the arithmetic follows the originals operation for
operation, so outputs match them to float rounding. Configuration (Primus-M, as COLIPRI):
864-d tokens, 16 blocks, 12 heads of 72 channels, SwiGLU MLP (hidden 2304) with an inner
LayerNorm, LayerNorm before the attention output projection, LayerScale, and 3D rotary
positions (12 frequency bands per axis, each rotating a channel pair: 3 x 12 x 2 = 72).

The Strata vision-language models add one token, the in-encoder CLS: it is prepended to
the patch tokens before block 1, starts as the mean patch embedding plus a learned offset,
and runs through all 16 blocks. The patches attend to it and it to them, by content only:
no rotary code on any attention score that involves the CLS (`Attention.forward_cls`).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

EMBED_DIM = 864
DEPTH = 16
NUM_HEADS = 12
MLP_HIDDEN = 2304          # int(864 * 4 * 2 / 3)
ROPE_BANDS = 12            # per spatial axis: rope dim 48 // 4
ROPE_TEMPERATURE = 10000.0
REF_MM_PER_TOKEN = 16.0    # metric rotary positions: one unit per 16 mm


# --- rotary positions (timm pos_embed_sincos) ------------------------------------------
def rope_bands(device=None) -> torch.Tensor:
    """timm ``freq_bands(12, temperature=10000, step=1)``."""
    exp = torch.arange(0, ROPE_BANDS, 1, dtype=torch.int64, device=device).to(torch.float32) / ROPE_BANDS
    return 1.0 / (ROPE_TEMPERATURE ** exp)


def grid_rope(grid: tuple[int, int, int]) -> torch.Tensor:
    """Rotary table ``[N, 144]`` of a token grid in grid units (CT models), as timm
    ``RotaryEmbeddingCat(48, in_pixels=False, feat_shape=grid, ref_feat_shape=grid)``
    builds it at construction: float32, on the CPU."""
    t = [torch.arange(s, dtype=torch.int64).to(torch.float32) + 0.0 for s in grid]
    t = [x / f * r for x, f, r in zip(t, grid, grid)]
    pos = torch.stack(torch.meshgrid(t, indexing="ij"), dim=-1).unsqueeze(-1) * rope_bands()
    n = int(torch.tensor(grid).prod())
    sin = pos.sin().reshape(n, -1).repeat_interleave(2, -1)
    cos = pos.cos().reshape(n, -1).repeat_interleave(2, -1)
    return torch.cat([sin, cos], -1)


def metric_rope(grid: tuple[int, int, int], patch: tuple[int, int, int], spacing_mm,
                device=None) -> torch.Tensor:
    """Rotary table ``[1, 1, N, 144]`` from token positions in millimeters (MR models):
    token index times patch size times voxel spacing, in units of 16 mm. At 16 mm per
    token it equals `grid_rope`. Computed on ``device`` (as the MR evaluation did)."""
    sp = torch.tensor([[float(s) for s in spacing_mm]], device=device)
    axes = [torch.arange(g, device=device, dtype=sp.dtype) for g in grid]
    idx = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    step = sp * torch.tensor(patch, device=device, dtype=sp.dtype)
    coords = idx.unsqueeze(0) * step.unsqueeze(1)
    t = coords / REF_MM_PER_TOKEN
    pos = (t.unsqueeze(-1) * rope_bands().to(device)).flatten(-2).repeat_interleave(2, dim=-1)
    return torch.cat([pos.sin(), pos.cos()], dim=-1).unsqueeze(1)


def _rot(x: torch.Tensor) -> torch.Tensor:
    return torch.stack([-x[..., 1::2], x[..., ::2]], -1).reshape(x.shape)


def apply_rope(x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
    """timm ``apply_rot_embed_cat`` (interleaved pairs)."""
    sin_emb, cos_emb = emb.chunk(2, -1)
    return x * cos_emb + _rot(x) * sin_emb


# --- stem resampling for MR thick-axis patch depths (multimodal-ct metric_rope) ---------
def _z_resize_matrix(pz: int, canonical: int = 16) -> torch.Tensor:
    eye = torch.eye(canonical).unsqueeze(1)
    r = F.interpolate(eye, size=pz, mode="linear", align_corners=False)
    return r.squeeze(1).T.contiguous()


def stem_pinv(pz: int, canonical: int = 16) -> torch.Tensor:
    """``pinv(R) [canonical, pz]``: FlexiViT pseudoinverse resampling of the stem kernel's
    thick axis from ``canonical`` to ``pz`` slices."""
    return torch.linalg.pinv(_z_resize_matrix(pz, canonical))


# --- transformer block (timm EvaBlock / EvaAttention / SwiGLU) --------------------------
class Attention(nn.Module):
    def __init__(self, dim: int = EMBED_DIM, num_heads: int = NUM_HEADS):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def _qkv(self, h):
        b, n, _ = h.shape
        q = self.q_proj(h).reshape(b, n, self.num_heads, -1).transpose(1, 2)
        k = self.k_proj(h).reshape(b, n, self.num_heads, -1).transpose(1, 2)
        v = self.v_proj(h).reshape(b, n, self.num_heads, -1).transpose(1, 2)
        return q, k, v

    def forward(self, h: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        """Patches only: rotary code on every score."""
        b, n, c = h.shape
        q, k, v = self._qkv(h)
        q = apply_rope(q, rope).type_as(v)
        k = apply_rope(k, rope).type_as(v)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0)
        return self.proj(self.norm(o.transpose(1, 2).reshape(b, n, c)))

    def forward_cls(self, h: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        """``[CLS; patches]`` (index 0 = CLS). Patch-patch scores carry the rotary code;
        every score involving the CLS is content only. The CLS row is one unrotated query.
        For the patch rows, softmax is invariant to a per-row shift, so the CLS column gets
        score 0 and each patch score -s_i (s_i = q_i . k_cls), carried by one extra
        dimension: queries [R q_i, -s_i], patch keys [R k_j, 1], CLS key [0, 0], zero-padded
        to a multiple of 8 for the fused kernels. Exact."""
        b, n1, c = h.shape
        q, k, v = self._qkv(h)
        d = q.shape[-1]
        qp = apply_rope(q[:, :, 1:], rope).type_as(v)
        kp = apply_rope(k[:, :, 1:], rope).type_as(v)
        o_cls = F.scaled_dot_product_attention(q[:, :, :1].type_as(v), k.type_as(v), v,
                                               dropout_p=0.0, scale=self.scale)
        acc = torch.promote_types(q.dtype, torch.float32)
        s = (q[:, :, 1:].to(acc) * k[:, :, :1].to(acc)).sum(-1, keepdim=True).type_as(v)
        pad = (-(d + 1)) % 8
        zq = qp.new_zeros(*qp.shape[:-1], pad)
        qa = torch.cat([qp, -s, zq], -1)
        ka = torch.cat([kp, torch.ones_like(s), zq], -1)
        ka = torch.cat([ka.new_zeros(b, ka.shape[1], 1, ka.shape[-1]), ka], 2)
        va = F.pad(v, (0, 1 + pad))
        o_p = F.scaled_dot_product_attention(qa, ka, va, dropout_p=0.0, scale=self.scale)[..., :d]
        o = torch.cat([o_cls, o_p], 2).transpose(1, 2).reshape(b, n1, c)
        return self.proj(self.norm(o))


class SwiGLU(nn.Module):
    def __init__(self, dim: int = EMBED_DIM, hidden: int = MLP_HIDDEN):
        super().__init__()
        self.fc1_g = nn.Linear(dim, hidden)
        self.fc1_x = nn.Linear(dim, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.norm(F.silu(self.fc1_g(x)) * self.fc1_x(x)))


class Block(nn.Module):
    def __init__(self, dim: int = EMBED_DIM, num_heads: int = NUM_HEADS):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.gamma_1 = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = SwiGLU(dim)
        self.gamma_2 = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, rope: torch.Tensor, cls: bool = False) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.gamma_1 * (self.attn.forward_cls(h, rope) if cls else self.attn(h, rope))
        return x + self.gamma_2 * self.mlp(self.norm2(x))


# --- encoder ---------------------------------------------------------------------------
class PrimusEncoder(nn.Module):
    """Patch-embedding stem + 16 blocks + final LayerNorm (+ the in-encoder CLS offset).

    ``patch``: (8, 8, 8) for the CT models (2 mm voxels, 16 mm tokens), (16, 16, 16) for
    the MR models (1 mm in-plane; the thick-axis kernel depth is resampled per series).
    """

    def __init__(self, patch: tuple[int, int, int], cls: bool):
        super().__init__()
        self.patch = tuple(int(p) for p in patch)
        self.patch_embed = nn.Conv3d(1, EMBED_DIM, kernel_size=self.patch, stride=self.patch)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(EMBED_DIM)
        self.cls_offset = nn.Parameter(torch.zeros(1, 1, EMBED_DIM)) if cls else None
        self._pinv: dict[int, torch.Tensor] = {}

    @property
    def has_cls(self) -> bool:
        return self.cls_offset is not None

    def embed(self, x: torch.Tensor, pz: int | None = None):
        """``[B, 1, X, Y, Z]`` -> (tokens ``[B, L, 864]``, grid). ``pz``: thick-axis patch
        depth if it differs from the stem's (MR), via pseudoinverse kernel resampling."""
        w = self.patch_embed.weight
        if pz is None or pz == w.shape[-1]:
            t = self.patch_embed(x)
        else:
            if pz not in self._pinv:
                self._pinv[pz] = stem_pinv(pz, w.shape[-1])
            pinv = self._pinv[pz].to(w.device)
            wz = torch.einsum("ocxyk,kp->ocxyp", w.float(), pinv.to(torch.float32)).to(w.dtype)
            t = F.conv3d(x, wz, self.patch_embed.bias, stride=(*self.patch[:2], pz))
        grid = tuple(int(g) for g in t.shape[2:])
        return t.flatten(2).transpose(1, 2), grid

    def run(self, seq: torch.Tensor, rope: torch.Tensor):
        """Blocks + final norm. Returns (CLS ``[B, 864]`` or None, patches ``[B, L, 864]``),
        both after the final norm."""
        if self.cls_offset is None:
            for blk in self.blocks:
                seq = blk(seq, rope)
            return None, self.norm(seq)
        seq = torch.cat([seq.mean(1, keepdim=True) + self.cls_offset.to(seq.dtype), seq], dim=1)
        for blk in self.blocks:
            seq = blk(seq, rope, cls=True)
        return self.norm(seq[:, 0]), self.norm(seq[:, 1:])
