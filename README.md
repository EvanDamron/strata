# strata

Loading, preprocessing and inference for the Strata 3D medical-imaging encoders from the MS
thesis *Non-Contrastive Vision-Language Pretraining for Volumetric Medical Imaging* (Evan
Damron, University of Kentucky, 2026). The package reproduces the thesis evaluation code's
outputs on the released weights (see [Exactness](#exactness)).

Weights: [Strata collection on Hugging Face](https://huggingface.co/collections/evn13/strata-3d-vision-language-encoders-for-ct-and-mri-6b2436b7d93cd39cb4019988). Thesis: [doi:10.13023/etd.2026.548](https://doi.org/10.13023/etd.2026.548).

| Model | Kind | What it gives |
|---|---|---|
| CT-MAE | `CTMAE` | CT masked autoencoder (Primus-M, 8³ patches): dense tokens, token-mean global vector |
| Strata-CT | `StrataCT` | CT vision-language model (LeVLJEPA, in-encoder CLS), aligned to KOS-V5 text |
| Strata-CT-InfoNCE | `StrataCT` | same architecture trained with InfoNCE |
| MR-MAE | `MRMAE` | brain and spine MRI masked autoencoder (16 × 16 × p_z patches, millimeter rotary positions) |
| Strata-MR-Mean | `StrataMR` | MR vision-language model; study vector = mean over the study's series |

## Install

```bash
pip install "strata[text] @ git+https://github.com/EvanDamron/strata"
```

Core dependencies: `torch`, `numpy`, `scipy`, `nibabel`, `safetensors`, `huggingface_hub`. The
`text` extra (`transformers>=5`, `peft`) is needed only for `encode_text`; the first call
downloads the 3.7B KOS-V5-Instruct base (about 7.5 GB, bfloat16) and needs that much GPU memory.

## Usage

Models load from a Hugging Face repo id or a local folder (`config.json`, `model.safetensors`,
and `text_adapter/` for the vision-language models). Every image input is a NIfTI path or a
`strata.Volume`; build one from an array with `strata.from_array(array, spacing, orientation)`,
where `orientation` names the anatomical direction each array axis increases towards (e.g.
`"LPS"`). CT intensities must be Hounsfield units.

### CT vision-language (Strata-CT, Strata-CT-InfoNCE)

```python
import strata

model = strata.StrataCT.from_pretrained("evn13/Strata-CT", device="cuda")
vol = strata.load_nifti("chest_ct.nii.gz")

img = model.encode_image(vol)                        # [1, 768], joint space, L2-normalized
labels = ["pleural effusion", "emphysema", "cardiomegaly"]
pos = model.encode_text([f"There is {x}." for x in labels])      # [3, 768]
neg = model.encode_text([f"There is no {x}." for x in labels])
scores = (img @ pos.T - img @ neg.T)[0]              # zero-shot score per label (the thesis "templated" style)

reports = ["Findings: ...", "Findings: ..."]
sim = img @ model.encode_text(reports).T             # image-report retrieval

vec = model.encode_image(vol, project=False)         # [1, 768] trained image vector before the heads
tokens = model.encode_tokens(vol)                    # whole-body dense tokens (TokenGrid)
```

### CT MAE

```python
model = strata.CTMAE.from_pretrained("evn13/CT-MAE", device="cuda")
grid = model.encode_tokens("chest_ct.nii.gz")        # TokenGrid: tokens [gx, gy, gz, 864]
body_tokens = grid.kept()                            # [n, 864], tokens at least 1/4 inside the body
feature = model.encode_image("chest_ct.nii.gz")      # [864], mean of those tokens
```

### MR vision-language (Strata-MR-Mean)

```python
model = strata.StrataMR.from_pretrained("evn13/Strata-MR-Mean", device="cuda")
study = ["t1w.nii.gz", "t2w.nii.gz", "flair.nii.gz"]  # one study: any number of series

img = model.encode_study(study)                      # [1, 768] joint space
txt = model.encode_text(["There is white matter hyperintensity.",
                         "There is no white matter hyperintensity."])
score = img @ txt[0] - img @ txt[1]
series_vec = model.series_vector(study[0])           # [768] one series' vector before the heads
tokens = model.encode_tokens(study[0])               # one series' dense tokens
```

### MR MAE

```python
model = strata.MRMAE.from_pretrained("evn13/MR-MAE", device="cuda")
grid = model.encode_tokens("flair.nii.gz")           # tokens [gx, gy, gz, 864], full extent
feature = model.encode_study(["t1w.nii.gz", "flair.nii.gz"])   # [864] mean over series of token means
```

`strata.from_pretrained(repo)` returns the right class for any of the five repos.

## Outputs

* `TokenGrid` (`encode_tokens`): `tokens` `[gx, gy, gz, 864]` after the encoder's final norm,
  `affine` (token index to RAS mm of the token center), `foreground` (fraction of each token
  inside the CT body mask, or non-zero for MR). `kept(0.25)` returns the tokens the thesis
  classifiers used.
* Joint-space embeddings are L2-normalized; compare by dot product (cosine).
* `scoring` (vision-language models): `"i2t"` is the default and the space every thesis
  zero-shot and retrieval number uses: image `predictor_v(pre_proj_v(v))` against text
  `pre_proj_t(t)`. LeVLJEPA trains each predictor to map one modality onto the other's
  pre-projection, never the two pre-projections onto each other. Alternatives for the LeVLJEPA
  models: `"t2i"` (image `pre_proj_v(v)` against text `predictor_t(pre_proj_t(t))`), `"sym"`
  (both, concatenated, 1536-d; cosine = the mean of the i2t and t2i cosines) and `"raw"` (the
  two pre-projections). The InfoNCE model has a single space (pre-projections; scoring `"i2t"`);
  its learned logit scale is in `config.json`.

## Preprocessing

The models expect exactly the inputs they were evaluated on; the package applies it.

**CT** (all CT models; COLIPRI's released preprocessing): HU clipped to [-1024, 3071],
reoriented to RAS (exact permutation), resampled linearly to 2 mm isotropic. Model intensities:
HU clipped to [-1000, 1000] and scaled to [-1, 1]. The network input is 192³ voxels (384 mm):
* image vectors (`encode_image` of the vision-language models): the single centered 192³
  crop/pad of the volume, padded with its minimum intensity;
* dense tokens (`encode_tokens`, `tiled=True`): overlapping 192³ tiles at a 96-voxel stride
  covering the bounding box of the body mask (HU > -500, largest component, holes filled per
  axial slice), padded with -1000 HU, each tile run with its own CLS; tokens are merged onto one
  8-voxel (16 mm) grid, each position taken from the tile where it is most central.
  `tiled=False` gives the tokens of the single centered crop.

**MR** (one series at a time, at its full extent, no crop): reoriented to RAS; the coarsest
axis (slice axis) keeps its native spacing dz, the other two are resampled linearly to 1 mm,
and the slice axis is moved last. Intensities are clipped to the 0.5 and 99.5 percentiles of
the non-zero voxels and z-scored with their mean and standard deviation. Tokens are 16 × 16 mm
in-plane and pz = 2^round(log2(16 / dz)) slices deep (pz in 1..32; the stem kernel is
resampled to that depth); each axis is padded at its far end to a whole token with the
normalized value of zero intensity. The thesis series were additionally cropped to 256 mm
in-plane about the brain before storage; the models have no absolute position embedding, so
no crop is applied here. A series already in this geometry can be passed as
`strata.Volume(array, affine, thick_axis=2)` to skip resampling.

CT-RATE volumes: their NIfTI headers do not carry the HU rescale or the true spacing; build the
volume from the raw voxels with the metadata's `RescaleSlope`/`RescaleIntercept` and
`XYSpacing`/`ZSpacing`, orientation `"LPS"` (`"LPI"` for feet-first scans).

## Exactness

`tests/forward_match/run.py` compares every output against the thesis evaluation code on the
same weights (random inputs, a synthetic body spanning several tiles, a CT-RATE validation
volume, an MR-RATE test study, sentences): tokens, token geometry and per-volume vectors are
bit-identical; token means, text embeddings and joint-space similarities agree to float
rounding (max |diff| below 1e-5, cosine 1.0000000). Precision: the thesis ran the CT models in float32 and the MR models in
float16 on GPU; `from_pretrained(..., dtype=torch.float16)` reproduces the latter exactly
(the default is float32). The text tower runs in bfloat16 as in training and the thesis CT
evaluation; the thesis MR evaluation ran it in float32, which `model.load_text_encoder(dtype=
torch.float32)` (about 15 GB) reproduces exactly (bfloat16 text embeddings differ from it by a
cosine of at least 0.9999).

## License

Code: CC BY-NC-SA 4.0 (`LICENSE`). `src/strata/_primus.py` contains code ported from timm and
dynamic-network-architectures under the Apache License 2.0; see
`src/strata/THIRD_PARTY_LICENSES`.
