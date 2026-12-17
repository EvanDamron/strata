"""The four Strata model kinds and their Hugging Face loading.

    CTMAE      CT masked autoencoder (image only)       dense tokens; global = token mean
    StrataCT   CT vision-language (LeVLJEPA or InfoNCE)  + in-encoder CLS, heads, text
    MRMAE      MR masked autoencoder (image only)       dense tokens; global = token mean
    StrataMR   MR vision-language (LeVLJEPA)             + in-encoder CLS, heads, text

`from_pretrained` reads ``config.json`` first, then ``model.safetensors``; the
vision-language models load their text tower on the first `encode_text` call (the KOS-V5
base from Hugging Face plus the model repo's ``text_adapter/``).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import geometry as geo
from . import preprocessing as pp
from ._primus import EMBED_DIM, PrimusEncoder, grid_rope, metric_rope
from .heads import JOINT_DIM, pre_projection, predictor

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"
TEXT_ADAPTER_DIR = "text_adapter"
SCORINGS = ("i2t", "t2i", "sym", "raw")


def _fetch(source: str, filename: str, revision=None, cache_dir=None, token=None) -> str:
    if os.path.isdir(source):
        path = os.path.join(source, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(source, filename, revision=revision, cache_dir=cache_dir, token=token)


def _fetch_dir(source: str, subfolder: str, revision=None, cache_dir=None, token=None) -> str:
    if os.path.isdir(source):
        return os.path.join(source, subfolder)
    from huggingface_hub import snapshot_download

    root = snapshot_download(source, allow_patterns=[f"{subfolder}/*"], revision=revision,
                             cache_dir=cache_dir, token=token)
    return os.path.join(root, subfolder)


@dataclass
class TokenGrid:
    """Dense patch tokens of one volume (CT) or series (MR), after the encoder's final norm.

    tokens      ``[gx, gy, gz, 864]`` float32 (CPU)
    affine      token index ``(i, j, k, 1)`` -> RAS mm of the token's center
    foreground  ``[gx, gy, gz]`` fraction of each token's voxels inside the body (CT body
                mask) or non-zero (MR)
    """

    tokens: torch.Tensor
    affine: np.ndarray
    foreground: np.ndarray

    def kept(self, min_fraction: float = pp.FG_MIN_FRACTION) -> torch.Tensor:
        """``[n, 864]`` tokens with at least ``min_fraction`` foreground, in grid (C) order."""
        return self.tokens[torch.from_numpy(self.foreground >= min_fraction)]

    def mean(self, min_fraction: float = pp.FG_MIN_FRACTION) -> torch.Tensor:
        return self.kept(min_fraction).mean(0)


class StrataModel(nn.Module):
    """Base class; ``StrataModel.from_pretrained`` returns the kind named in the config."""

    model_type = ""

    def __init__(self, config: dict):
        super().__init__()
        self.config = dict(config)
        self.objective = config["objective"]
        self.encoder = PrimusEncoder(tuple(config["patch_size"]), cls=self.objective != "mae")
        self._source: tuple = (None, None, None, None)
        self.text_encoder = None

    # --- loading ---------------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, repo_or_path: str, *, revision: str | None = None, device=None,
                        dtype: torch.dtype | None = None, cache_dir: str | None = None,
                        token: str | bool | None = None) -> StrataModel:
        """A released model from a Hugging Face repo id or a local folder.

        ``dtype``: precision of the image encoder (default float32; the heads always run in
        float32). The thesis evaluated the MR models in float16 on GPU and the CT models in
        float32."""
        from safetensors.torch import load_file

        src = (repo_or_path, revision, cache_dir, token)
        with open(_fetch(repo_or_path, CONFIG_NAME, revision, cache_dir, token)) as fh:
            config = json.load(fh)
        kind = _KINDS.get(config.get("model_type"))
        if kind is None:
            raise ValueError(f"{repo_or_path}: unknown model_type {config.get('model_type')!r}")
        if not issubclass(kind, cls):
            raise ValueError(f"{repo_or_path} is a {kind.__name__}, not a {cls.__name__}")
        model = kind(config)
        model.load_state_dict(load_file(_fetch(repo_or_path, WEIGHTS_NAME, revision, cache_dir, token)))
        model._source = src
        model.eval().requires_grad_(False)
        if device is not None:
            model.to(device)
        if dtype is not None:
            model.set_encoder_dtype(dtype)
        return model

    def set_encoder_dtype(self, dtype: torch.dtype) -> StrataModel:
        self.encoder.to(dtype)
        if getattr(self, "projector", None) is not None:
            self.projector.to(dtype)
        return self

    @property
    def device(self) -> torch.device:
        return self.encoder.patch_embed.weight.device

    @property
    def encoder_dtype(self) -> torch.dtype:
        return self.encoder.patch_embed.weight.dtype


# --- vision-language mixin ---------------------------------------------------------------
class _VisionLanguage:
    """Heads, text tower and scorings of the vision-language models.

    Joint-space scorings (``scoring``), all L2-normalized and compared by cosine:
      i2t  (default, the thesis numbers)  image predictor(pre_proj(v)) vs text pre_proj(t)
      t2i  image pre_proj(v) vs text predictor(pre_proj(t))
      sym  [i2t image, t2i image] / sqrt 2 vs [i2t text, t2i text] / sqrt 2  (1536-d; the
           mean of the i2t and t2i cosines)
      raw  image pre_proj(v) vs text pre_proj(t)
    LeVLJEPA trains the predictors to map each modality onto the other's (stop-gradient)
    pre-projection, never the two pre-projections onto each other. The InfoNCE model aligns
    the pre-projections directly and has only that space (scoring "i2t").
    """

    def _init_heads(self, config: dict):
        self.projector = nn.Linear(EMBED_DIM, JOINT_DIM)
        self.vision_pre_proj = pre_projection(JOINT_DIM)
        self.text_pre_proj = pre_projection(config["text"]["embed_dim"])
        if self.objective == "levljepa":
            self.projector_vision = predictor()
            self.projector_text = predictor()
        self.default_scoring = config.get("default_scoring", "i2t")

    def _scoring(self, scoring):
        s = scoring or self.default_scoring
        if s not in SCORINGS or (self.objective != "levljepa" and s != "i2t"):
            raise ValueError(f"scoring {s!r} for a {self.objective} model")
        return s

    def _image_heads(self, v: torch.Tensor, scoring=None) -> torch.Tensor:
        s = self._scoring(scoring)
        z = self.vision_pre_proj(v.float())
        if self.objective != "levljepa" or s in ("t2i", "raw"):
            return F.normalize(z, dim=-1)
        h = F.normalize(self.projector_vision(z), dim=-1)
        if s == "i2t":
            return h
        return torch.cat([h, F.normalize(z, dim=-1)], -1) / 2 ** 0.5

    def _text_heads(self, t: torch.Tensor, scoring=None) -> torch.Tensor:
        s = self._scoring(scoring)
        z = self.text_pre_proj(t.float())
        if self.objective != "levljepa" or s in ("i2t", "raw"):
            return F.normalize(z, dim=-1)
        h = F.normalize(self.projector_text(z), dim=-1)
        if s == "t2i":
            return h
        return torch.cat([F.normalize(z, dim=-1), h], -1) / 2 ** 0.5

    def _project_cls(self, cls: torch.Tensor) -> torch.Tensor:
        return F.linear(cls, self.projector.weight, self.projector.bias)

    def load_text_encoder(self, device=None, adapter_dir: str | None = None,
                          dtype: torch.dtype = torch.bfloat16):
        """Load the text tower on ``device`` (default: the model's). ``dtype`` of the base: bfloat16
        (about 7.5 GB; training and the thesis CT evaluation) or float32 (about 15 GB; the thesis
        MR evaluation)."""
        from .text import KOSTextEncoder

        src, revision, cache_dir, token = self._source
        if adapter_dir is None:
            if src is None:
                raise ValueError("no model source to find text_adapter/ in; pass adapter_dir")
            adapter_dir = _fetch_dir(src, TEXT_ADAPTER_DIR, revision, cache_dir, token)
        tcfg = self.config["text"]
        enc = KOSTextEncoder(adapter_dir, base=tcfg["base_model"], revision=tcfg["base_revision"],
                             cache_dir=cache_dir, token=token, dtype=dtype)
        # kept outside the module tree, so .to()/.half() on the model leave it alone
        self.__dict__["text_encoder"] = enc.to(device if device is not None else self.device)
        return self.text_encoder

    @torch.no_grad()
    def encode_text(self, sentences: list[str], scoring: str | None = None,
                    batch_size: int = 32) -> torch.Tensor:
        """``[n, 768]`` (``[n, 1536]`` for scoring "sym") L2-normalized text embeddings."""
        if isinstance(sentences, str):
            sentences = [sentences]
        if self.text_encoder is None:
            self.load_text_encoder()
        out = [self._text_heads(self.text_encoder(list(sentences[i:i + batch_size])).to(self.device), scoring)
               for i in range(0, len(sentences), batch_size)]
        return torch.cat(out)


# --- CT ----------------------------------------------------------------------------------
class _CT(StrataModel):
    def preprocess(self, volume) -> torch.Tensor:
        """The single centered input ``[1, 1, 192, 192, 192]`` of a CT volume (HU)."""
        values, aff = pp.ct_resample(volume, self.device)
        return pp.ct_center_crop(values, aff)[0]

    def forward(self, x: torch.Tensor):
        """``[B, 1, 192, 192, 192]`` model intensities -> (CLS ``[B, 864]`` after the final
        norm or None, tokens ``[B, 864, 24, 24, 24]`` after the final norm)."""
        x = x.to(self.device, self.encoder_dtype)
        seq, grid = self.encoder.embed(x)
        if grid != (24, 24, 24):
            raise ValueError(f"CT input must be 192^3 voxels (24^3 tokens), got grid {grid}")
        if getattr(self, "_rope", None) is None or self._rope.device != x.device:
            self._rope = grid_rope(grid).to(x.device)
        cls, patches = self.encoder.run(seq, self._rope)
        return cls, patches.transpose(1, 2).reshape(x.shape[0], EMBED_DIM, *grid)

    @torch.no_grad()
    def encode_tokens(self, volume, tiled: bool = True, batch_size: int = 1) -> TokenGrid:
        """Dense tokens of a CT volume. ``tiled=True`` (the thesis classification and
        localization readout): overlapping 192^3 tiles at stride 96 over the body's bounding
        box, merged onto one grid taking each token from the tile where it is most central.
        ``tiled=False``: the tokens of the single centered crop."""
        values, aff = pp.ct_resample(volume, self.device)
        body = pp.ct_body_mask(values)
        patch = pp.CT_PATCH
        if not tiled:
            x, t_aff = pp.ct_center_crop(values, aff)
            tok = self(x)[1][0].float().cpu()
            fg, _ = geo.center_crop_or_pad(body, aff, pp.CT_TILE, fill=False)
            return TokenGrid(tok.permute(1, 2, 3, 0).contiguous(), geo.token_affine(t_aff, (patch,) * 3),
                             geo.token_fraction(fg, (patch,) * 3))
        origins = pp.ct_tiles(values, body)
        tile = pp.CT_TILE
        g_tile = (tile // patch,) * 3
        u0 = origins.min(axis=0)
        u_grid = (origins.max(axis=0) + tile - u0) // patch
        cent = geo.centrality(g_tile)
        best = np.full(tuple(u_grid), -1.0)
        feats = np.zeros(tuple(u_grid) + (EMBED_DIM,), np.float32)
        for b0 in range(0, len(origins), batch_size):
            batch = origins[b0:b0 + batch_size]
            x = torch.stack([pp.ct_normalize(geo.extract_tile(values, aff, o, (tile,) * 3, fill=-1000.0)[0])
                             for o in batch])[:, None]
            y = self(x)[1].float().cpu().numpy()
            for o, yt in zip(batch, y):
                off = (o - u0) // patch
                sl = tuple(slice(a, a + g) for a, g in zip(off, g_tile))
                win = cent > best[sl]
                best[sl] = np.where(win, cent, best[sl])
                feats[sl][win] = np.moveaxis(yt, 0, -1)[win]
        fg, _ = geo.extract_tile(body, aff, u0, u_grid * patch, fill=False)
        m = np.eye(4)
        m[:3, :3] = np.diag([float(patch)] * 3)
        m[:3, 3] = u0 + (patch - 1) / 2.0
        return TokenGrid(torch.from_numpy(feats), np.asarray(aff, float) @ m,
                         geo.token_fraction(fg, (patch,) * 3))


class CTMAE(_CT):
    """CT masked autoencoder (Primus-M, 8^3 patches of 2 mm voxels)."""

    model_type = "ct-mae"

    @torch.no_grad()
    def encode_image(self, volume) -> torch.Tensor:
        """``[864]``: mean of the whole-body (tiled) tokens with at least 1/4 body, the
        thesis linear-probe feature of this model."""
        return self.encode_tokens(volume, tiled=True).mean()


class StrataCT(_VisionLanguage, _CT):
    """CT vision-language model: Primus-M with the in-encoder CLS, aligned to KOS-V5 text."""

    model_type = "strata-ct"

    def __init__(self, config: dict):
        super().__init__(config)
        self._init_heads(config)

    @torch.no_grad()
    def encode_image(self, volume, project: bool = True, scoring: str | None = None) -> torch.Tensor:
        """``[B, 768]`` image embeddings from the single centered 192^3 crop (a volume, or a
        preprocessed ``[B, 1, 192, 192, 192]`` tensor). ``project=True``: L2-normalized in
        the joint text-image space (see `scoring`); ``project=False``: the trained image
        vector before the heads (CLS through the final norm and the 864 -> 768 projector)."""
        x = volume if torch.is_tensor(volume) else self.preprocess(volume)
        v = self._project_cls(self(x)[0]).float()
        return self._image_heads(v, scoring) if project else v


# --- MR ----------------------------------------------------------------------------------
class _MR(StrataModel):
    def preprocess(self, series) -> pp.MRInput:
        return pp.mr_input(series)

    def forward(self, inp: pp.MRInput):
        """One prepared series -> (CLS ``[1, 864]`` after the final norm or None, tokens
        ``[864, gx, gy, gz]`` float32 after the final norm)."""
        x = torch.as_tensor(inp.image, device=self.device, dtype=self.encoder_dtype)[None, None]
        seq, grid = self.encoder.embed(x, pz=inp.pz)
        rope = metric_rope(grid, (pp.MR_PATCH, pp.MR_PATCH, inp.pz),
                           (pp.MR_INPLANE_MM, pp.MR_INPLANE_MM, inp.dz), device=self.device)
        cls, patches = self.encoder.run(seq, rope)
        return cls, patches[0].float().T.reshape(EMBED_DIM, *grid)

    @torch.no_grad()
    def encode_tokens(self, series) -> TokenGrid:
        """Dense tokens of one series at its full extent (16 x 16 mm x pz slices each)."""
        inp = series if isinstance(series, pp.MRInput) else self.preprocess(series)
        tok = self(inp)[1].cpu()
        return TokenGrid(tok.permute(1, 2, 3, 0).contiguous(),
                         geo.token_affine(inp.affine, (pp.MR_PATCH, pp.MR_PATCH, inp.pz)),
                         inp.nonzero_fraction)


class MRMAE(_MR):
    """MR masked autoencoder (Primus-M, 16^3 patches, metric rotary positions)."""

    model_type = "mr-mae"

    @torch.no_grad()
    def encode_image(self, series) -> torch.Tensor:
        """``[864]``: mean of the series' tokens with at least 1/4 non-zero voxels."""
        return self.encode_tokens(series).mean()

    @torch.no_grad()
    def encode_study(self, series_list) -> torch.Tensor:
        """``[864]``: mean over the study's series of `encode_image` (the thesis
        linear-probe feature; series without such tokens are skipped)."""
        means = [g.mean() for g in map(self.encode_tokens, series_list)
                 if (g.foreground >= pp.FG_MIN_FRACTION).any()]
        return torch.stack(means).mean(0)


class StrataMR(_VisionLanguage, _MR):
    """MR vision-language model: each series is encoded with its own in-encoder CLS; the
    study vector is the mean of the series vectors (the training fusion)."""

    model_type = "strata-mr"

    def __init__(self, config: dict):
        super().__init__(config)
        self._init_heads(config)

    @torch.no_grad()
    def series_vector(self, series) -> torch.Tensor:
        """``[768]`` float32: one series' CLS through the final norm and the projector."""
        inp = series if isinstance(series, pp.MRInput) else self.preprocess(series)
        return self._project_cls(self(inp)[0])[0].float()

    @torch.no_grad()
    def encode_image(self, series, project: bool = True, scoring: str | None = None) -> torch.Tensor:
        """``[1, 768]``: one series as a study of one (see `encode_study`)."""
        return self.encode_study([series], project=project, scoring=scoring)

    @torch.no_grad()
    def encode_study(self, series_list, project: bool = True, scoring: str | None = None) -> torch.Tensor:
        """``[1, 768]``: the study vector, the mean of the series vectors; with
        ``project=True`` L2-normalized in the joint text-image space (``scoring`` as for
        `StrataCT`), else the raw study vector."""
        v = torch.stack([self.series_vector(s) for s in series_list]).mean(0, keepdim=True)
        return self._image_heads(v, scoring) if project else v


_KINDS = {k.model_type: k for k in (CTMAE, StrataCT, MRMAE, StrataMR)}
