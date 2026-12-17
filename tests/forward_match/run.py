"""Forward match: `strata` against the thesis evaluation loaders (ctbench) on the same weights.

Needs the thesis evaluation code and the raw training checkpoints, so it runs only where those
exist (not in CI):

    export CTBENCH_MMCT_ROOT=<dir with src/ (multimodal-ct), models_ext/KOS-V5-{Instruct,Retriever},
                              runs/... (the five training checkpoints at their registry paths)>
    export PYTHONPATH=<ctbench checkout>:<this repo>/src
    python tests/forward_match/run.py --hf <exported folders> --samples <samples dir> --out <json>

Samples: <samples>/ct-rate holds one CT-RATE validation volume in the official layout
(valid/<patient>/<study>/<id>.nii.gz) with metadata/validation_metadata.csv; <samples>/mr-rate/
store/test holds the series of one MR-RATE test study in the preprocessed store layout
(<study>__<series>.zarr). For every model: (a) random input, (b) the real CT volume or MR
study, plus text for the vision-language models. Reported per output: max |diff| and the
minimum cosine over rows.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
import torch

import strata
from strata import preprocessing as pp

CT_ID = "valid_1001_a_1"
MR_STUDY = "226OQHANFE"
CT_TEXT = ["There is pleural effusion.", "There is no pleural effusion.", "There is emphysema.",
           "There is no emphysema.",
           "Findings: Mild cardiomegaly. Bilateral lower lobe subsegmental atelectasis. "
           "No pleural effusion or pneumothorax. Several sub-centimeter nodules in the right upper lobe."]
MR_TEXT = ["There is white matter hyperintensity.", "There is no white matter hyperintensity.",
           "There is acute infarct.", "There is no acute infarct.",
           "Findings: Scattered periventricular and subcortical T2/FLAIR hyperintensities, consistent "
           "with chronic small vessel ischemic change. No acute infarct, hemorrhage or mass effect."]
ARMS = {"CT-MAE": "mae_pool_ncsa_ep12", "Strata-CT": "enccls_headlr3e4_kos_lora_wsd_ctrate",
        "Strata-CT-InfoNCE": "enccls_infonce_headlr3e4_kos_lora_wsd_ctrate",
        "MR-MAE": "mae_native_full_p16", "Strata-MR-Mean": "mri_f0_mean_kos_lora_wsd"}
ROWS: list[dict] = []


def compare(model, case, output, ref, pkg, rows=True):
    """Max |diff| and the minimum cosine over rows (``rows=False``: of the whole array)."""
    a = torch.as_tensor(np.asarray(ref, np.float64)).double()
    b = torch.as_tensor(np.asarray(pkg.detach().cpu() if torch.is_tensor(pkg) else pkg, np.float64)).double()
    if a.shape != b.shape:
        raise AssertionError(f"{model} {case} {output}: shapes {tuple(a.shape)} vs {tuple(b.shape)}")
    if rows and a.ndim > 1:
        a2, b2 = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    else:
        a2, b2 = a.reshape(1, -1), b.reshape(1, -1)
    cos = torch.nn.functional.cosine_similarity(a2, b2, dim=-1)
    row = {"model": model, "case": case, "output": output, "shape": list(a.shape),
           "max_abs_diff": float((a - b).abs().max()), "min_cos": float(cos.min()),
           "ref_max_abs": float(a.abs().max())}
    ROWS.append(row)
    print(f"  {model:18s} {case:16s} {output:28s} max|d| {row['max_abs_diff']:.3e}  min cos {row['min_cos']:.8f}"
          f"  shape {tuple(a.shape)}", flush=True)


def grid_tokens(tok_out):
    """ctbench TokenOutput -> [gx, gy, gz, D]."""
    return np.asarray(tok_out.tokens).reshape(*tok_out.grid, -1)


def free():
    gc.collect()
    torch.cuda.empty_cache()


# --- data ------------------------------------------------------------------------------
def ct_reference_volume(samples: Path):
    os.environ["CTBENCH_CTRATE_METADATA_DIR"] = str(samples / "ct-rate" / "metadata")
    os.environ["CTBENCH_CTRATE_NIFTI_DIR"] = str(samples / "ct-rate")
    os.environ.pop("CTBENCH_CTRATE_NPY_DIR", None)
    from ctbench.data import ctrate

    return ctrate.load_volume(CT_ID)


def ct_package_volume(samples: Path):
    """The CT-RATE NIfTI as a user would load it: raw values rescaled to HU with the metadata's
    RescaleSlope/Intercept, spacing from the metadata, axes LPS (head-first scan)."""
    import csv

    import nibabel as nib

    with open(samples / "ct-rate" / "metadata" / "validation_metadata.csv", newline="") as fh:
        row = next(r for r in csv.DictReader(fh) if r["VolumeName"] == f"{CT_ID}.nii.gz")
    xy = [float(v) for v in row["XYSpacing"].strip("[]").split(",")]
    img = nib.load(str(samples / "ct-rate" / "valid" / "valid_1001" / "valid_1001_a" / f"{CT_ID}.nii.gz"))
    raw = np.asarray(img.dataobj.get_unscaled(), dtype=np.float32)
    hu = raw * np.float32(row["RescaleSlope"]) + np.float32(row["RescaleIntercept"])
    return strata.from_array(hu, spacing=(xy[0], xy[1], float(row["ZSpacing"])), orientation="LPS")


def mr_series(samples: Path):
    """The study's series as ctbench reads the store: de-quantized intensities, stored affine,
    slice axis last (`thick_axis=2`)."""
    import zarr

    out = []
    for p in sorted((samples / "mr-rate" / "store" / "test").glob(f"{MR_STUDY}__*.zarr")):
        g = zarr.open_group(str(p), mode="r")
        raw = np.asarray(g["image"][:], dtype=np.float32)
        arr = raw * np.float32(g.attrs.get("intensity_scale", 1.0)) + np.float32(g.attrs.get("intensity_offset", 0.0))
        out.append((p.stem, arr, np.asarray(g.attrs["stored_affine_ras"], np.float64)))
    return out


def synthetic_ct(seed=0):
    """A synthetic body larger than one 384 mm tile (oblique-free, axes LPS, 1.2 x 1.2 x 1.6 mm,
    560 mm long): soft tissue with noise, two air-filled "lungs", air outside, -3024 padding."""
    rng = np.random.default_rng(seed)
    shape = (360, 300, 350)
    i, j, k = np.meshgrid(*[np.linspace(-1, 1, n, dtype=np.float32) for n in shape], indexing="ij")
    body = (i / 0.95) ** 2 + (j / 0.8) ** 2 < 1.0
    lungs = (((np.abs(i) - 0.4) / 0.3) ** 2 + (j / 0.5) ** 2 < 1.0) & (np.abs(k) < 0.6)
    hu = np.where(body, 40.0, -1000.0) + rng.normal(0, 30, shape)
    hu = np.where(lungs, -850.0 + rng.normal(0, 40, shape), hu).astype(np.float32)
    hu[:8] = -3024.0
    return hu, (1.2, 1.2, 1.6)


def random_mr_volume(seed=0):
    """A synthetic oblique series needing the full MR geometry path (reorientation, in-plane
    resampling, slice axis moved last): 0.9 x 0.9 mm in-plane, 5 mm slices along array axis 0."""
    rng = np.random.default_rng(seed)
    arr = np.clip(rng.normal(300, 120, (30, 200, 180)), 0, None).astype(np.float32)
    arr[:, :20] = 0.0
    th = np.deg2rad(8.0)
    rot = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    aff = np.eye(4)
    aff[:3, :3] = rot @ np.array([[0, 0, -0.9], [0, 0.9, 0], [5.0, 0, 0]])
    aff[:3, 3] = [80.0, -100.0, -60.0]
    return arr, aff


# --- CT --------------------------------------------------------------------------------
def run_ct(name: str, hf: Path, samples: Path, device: str):
    from ctbench.registry import mmct_enc_cls
    from ctbench.registry import multimodal_ct as mm
    from multimodal_ct.eval.checkpoint import load_vision_tower

    arm = ARMS[name]
    ckpt = mm._ckpt_arg(mm.CT_ARMS[arm][0])
    vl = name != "CT-MAE"
    model = strata.StrataModel.from_pretrained(str(hf / name), device=device)
    torch.manual_seed(0)
    x = torch.rand(1, 1, 192, 192, 192) * 2 - 1

    # (a) random input
    if vl:
        tower, _ = mmct_enc_cls.load_tower(ckpt, device)
        with torch.no_grad():
            ref_tok, ref_cls = tower.encode(x), mmct_enc_cls.cls_vector(tower, x)
    else:
        tower, _ = load_vision_tower(ckpt, image_size=192, device=device)
        with torch.no_grad():
            ref_tok = tower.encode(x)
    with torch.no_grad():
        cls, tok = model(x)
    compare(name, "random", "tokens [864,24^3]", ref_tok[0].cpu(), tok[0])
    if vl:
        compare(name, "random", "image vector (pre-head)", ref_cls[0].cpu(), model._project_cls(cls)[0])
    del tower
    free()

    # (a') a synthetic body spanning several tiles (tiling and merging)
    hu, sp = synthetic_ct()
    from ctbench.geometry import Volume, affine_from_code, reorient_to_ras

    ra, rf = reorient_to_ras(np.clip(hu, -1024, 3071), affine_from_code("LPS", sp, hu.shape))
    enc = mm.ct_arm(arm, device=device)
    full = enc.tokens(Volume(array=ra, affine=rf, case_id="synthetic"), "patch_full")
    g = model.encode_tokens(strata.from_array(hu, sp, "LPS"), tiled=True)
    compare(name, "synthetic", f"tiled tokens {list(full.grid)}", grid_tokens(full), g.tokens)
    compare(name, "synthetic", "token affine", full.affine, g.affine, rows=False)
    compare(name, "synthetic", "token body fraction", full.fg.reshape(full.grid), g.foreground, rows=False)
    del enc
    free()

    # (b) the CT-RATE validation volume
    ref_vol, vol = ct_reference_volume(samples), ct_package_volume(samples)
    enc = mm.ct_arm(arm, device=device)
    full = enc.tokens(ref_vol, "patch_full")
    g = model.encode_tokens(vol, tiled=True)
    compare(name, CT_ID, f"tiled tokens {list(full.grid)}", grid_tokens(full), g.tokens)
    compare(name, CT_ID, "token affine", full.affine, g.affine, rows=False)
    compare(name, CT_ID, "token body fraction", full.fg.reshape(full.grid), g.foreground, rows=False)
    if not vl:
        keep = full.fg >= 0.25
        compare(name, CT_ID, "global (kept-token mean)", np.asarray(full.tokens)[keep].mean(0),
                model.encode_image(vol))
        del enc
        free()
        return
    pooled = enc.tokens(ref_vol, "pooled").tokens[0]
    compare(name, CT_ID, "image vector (pre-head)", pooled, model.encode_image(vol, project=False)[0])
    del enc
    free()
    text = mmct_enc_cls.EncClsNativeText(ckpt, device, scoring="i2t")
    ref_img, ref_txt = text.embed_image(ref_vol), text.encode(CT_TEXT)
    img, txt = model.encode_image(vol), model.encode_text(CT_TEXT)
    compare(name, CT_ID, "image joint (i2t)", ref_img, img[0])
    compare(name, "text", "text joint (i2t)", ref_txt, txt)
    compare(name, CT_ID, "similarity image x text", ref_txt @ ref_img, (txt @ img[0]).cpu())
    if name == "Strata-CT":
        for sc in ("t2i", "sym", "raw"):
            text.scoring = sc
            ri, rt = text.embed_image(ref_vol), text.encode(CT_TEXT)
            pi, pt = model.encode_image(vol, scoring=sc), model.encode_text(CT_TEXT, scoring=sc)
            compare(name, CT_ID, f"similarity ({sc})", rt @ ri, (pt @ pi[0]).cpu())
    del text, model
    free()


# --- MR --------------------------------------------------------------------------------
def run_mr(name: str, hf: Path, samples: Path, device: str, dtype: torch.dtype):
    from ctbench.geometry import Volume
    from ctbench.registry import multimodal_ct as mm

    arm = ARMS[name]
    vl = name != "MR-MAE"
    tag = "fp16" if dtype == torch.float16 else "fp32"
    model = strata.StrataModel.from_pretrained(str(hf / name), device=device, dtype=dtype)
    enc = mm.mr_arm(arm, device=device)       # ctbench: float16 on CUDA, float32 on CPU

    def both(case, arr, aff, thick_axis):
        rv = Volume(array=arr, affine=aff, case_id=case, thick_axis=thick_axis)
        full = enc.tokens(rv, "patch_full")
        pv = pp.Volume(arr, aff, thick_axis=thick_axis)
        g = model.encode_tokens(pv)
        compare(name, f"{case} {tag}", f"tokens {list(full.grid)}", grid_tokens(full), g.tokens)
        compare(name, f"{case} {tag}", "token non-zero fraction", full.fg.reshape(full.grid), g.foreground,
                rows=False)
        out = {"pkg_vol": pv, "ref_tokens": full, "pkg_grid": g}
        if vl:
            ref_vec = enc.tokens(rv, "pooled").tokens[0]
            vec = model.series_vector(pv)
            compare(name, f"{case} {tag}", "series vector (pre-head)", ref_vec, vec)
            out["ref_vec"] = ref_vec
        return out

    arr, aff = random_mr_volume()
    both("random", arr, aff, None)
    outs = [both(sid.split("__")[1], a, f, 2) for sid, a, f in mr_series(samples)]
    vols = [o["pkg_vol"] for o in outs]
    if not vl:
        ref_means = [np.asarray(o["ref_tokens"].tokens)[o["ref_tokens"].fg >= 0.25].mean(0) for o in outs]
        compare(name, f"{MR_STUDY} {tag}", f"study global ({len(vols)} series)", np.mean(ref_means, 0),
                model.encode_study(vols))
        del enc, model
        free()
        return
    ref_study = np.mean([o["ref_vec"] for o in outs], 0)
    compare(name, f"{MR_STUDY} {tag}", f"study vector ({len(vols)} series)", ref_study,
            model.encode_study(vols, project=False)[0])
    if device == "cuda" or not torch.cuda.is_available():   # joint space: once, on the GPU run
        from ctbench.vl.mr_joint import MRJointSpace

        js = MRJointSpace(mm._ckpt_arg(mm.MR_ARMS[arm]), device)
        ref_img, ref_txt = js.image(ref_study[None])[0], js.text(MR_TEXT)
        img = model.encode_study(vols)[0]
        compare(name, f"{MR_STUDY} {tag}", "study joint (i2t)", ref_img, img)
        del js
        free()
        # MRJointSpace runs the KOS base in float32 (`.float()`); the package default is bfloat16
        for tdt in (torch.float32, torch.bfloat16):
            model.load_text_encoder(dtype=tdt)
            txt, tt = model.encode_text(MR_TEXT), "fp32" if tdt == torch.float32 else "bf16"
            compare(name, f"text {tt}", "text joint (i2t)", ref_txt, txt)
            compare(name, f"{MR_STUDY} {tag}", f"similarity study x text {tt}", ref_txt @ ref_img,
                    (txt @ img).cpu())
            model.__dict__["text_encoder"] = None
            free()
    del enc, model
    free()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=list(ARMS))
    a = ap.parse_args()
    from ctbench.registry import multimodal_ct as mm

    mm.import_multimodal_ct()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in a.only:
        print(f"== {name}", flush=True)
        if name.startswith(("CT", "Strata-CT")):
            run_ct(name, a.hf, a.samples, device)
        else:
            run_mr(name, a.hf, a.samples, device, torch.float16 if device == "cuda" else torch.float32)
            run_mr(name, a.hf, a.samples, "cpu", torch.float32)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(ROWS, indent=1))
    worst = min(r["min_cos"] for r in ROWS)
    print(f"{len(ROWS)} comparisons, worst cosine {worst:.8f}")


if __name__ == "__main__":
    main()
