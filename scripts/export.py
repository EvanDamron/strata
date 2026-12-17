"""Training checkpoints -> Hugging Face model folders.

    python scripts/export.py --raw <raw dir> --out <hf dir> [--only Strata-CT ...]

<raw dir>/<name>/last.ckpt is a Lightning checkpoint of the training run (vision-language
runs also carry kos_adapter/, the trained LoRA saved by PEFT). Each release folder gets:

    config.json          the model kind and what the loader needs
    model.safetensors    float32 inference weights only: the image encoder (+ in-encoder CLS
                         offset, 864 -> 768 projector and the alignment heads for the
                         vision-language models). Dropped: optimizer and trainer state, the
                         MAE decoders and mask tokens, COLIPRI's attention poolers (frozen and
                         unused by every readout), the SIGReg buffer, the frozen KOS base.
    text_adapter/        (vision-language) PEFT LoRA adapter + tokenizer for KOS-V5-Instruct

The LoRA written is the checkpoint's (what the evaluation loaded); the run's kos_adapter/ is
checked to hold the same tensors. Every folder is reloaded with `strata` before it is kept.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from strata.models import _KINDS  # noqa: E402
from strata.text import KOS_BASE, KOS_BASE_REVISION, MAX_LENGTH, TEXT_DIM  # noqa: E402

# release name -> (raw dir, model_type, objective, patch size)
RELEASES = {
    "CT-MAE": ("ct-mae", "ct-mae", "mae", (8, 8, 8)),
    "Strata-CT": ("strata-ct", "strata-ct", "levljepa", (8, 8, 8)),
    "Strata-CT-InfoNCE": ("strata-ct-infonce", "strata-ct", "infonce", (8, 8, 8)),
    "MR-MAE": ("mr-mae", "mr-mae", "mae", (16, 16, 16)),
    "Strata-MR-Mean": ("strata-mr-mean", "strata-mr", "levljepa", (16, 16, 16)),
}
V = "model.vision_encoder."
LORA = "model.text_encoder.backbone."
MAX_LOGIT_SCALE = math.log(100.0)      # training clamp of the InfoNCE log-scale
ADAPTER_FILES = ("adapter_config.json", "tokenizer.json", "tokenizer_config.json")


def convert(sd: dict, objective: str) -> dict:
    """Training state dict -> release tensors (float32, contiguous)."""
    out = {"encoder.patch_embed.weight": sd[V + "backbone.down_projection.proj.weight"],
           "encoder.patch_embed.bias": sd[V + "backbone.down_projection.proj.bias"],
           "encoder.norm.weight": sd[V + "backbone.eva.norm.weight"],
           "encoder.norm.bias": sd[V + "backbone.eva.norm.bias"]}
    pre = V + "backbone.eva.blocks."
    out.update({"encoder.blocks." + k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)})
    if objective != "mae":
        out["encoder.cls_offset"] = sd[V + "enc_cls_offset"]
        out["projector.weight"] = sd[V + "projector.weight"].flatten(1)
        out["projector.bias"] = sd[V + "projector.bias"]
        heads = ["vision_pre_proj", "text_pre_proj"]
        if objective == "levljepa":
            heads += ["projector_vision", "projector_text"]
        for h in heads:
            out.update({k[len("model."):]: v for k, v in sd.items() if k.startswith(f"model.{h}.")})
    return {k: (v.float() if v.is_floating_point() else v).contiguous().clone() for k, v in out.items()}


def dropped(sd: dict, kept_sources: set) -> list[str]:
    groups = set()
    for k in sd:
        if k in kept_sources or "lora_" in k:
            continue
        parts = k.split(".")
        groups.add(".".join(parts[:4] if parts[1] == "vision_encoder" else parts[:3]))
    return sorted(groups)


def lora_tensors(sd: dict) -> dict:
    """Checkpoint LoRA -> PEFT adapter file keys."""
    out = {}
    for k, v in sd.items():
        if k.startswith(LORA) and "lora_" in k:
            out[k[len(LORA):].replace(".default.weight", ".weight")] = v.float().contiguous().clone()
    return out


def export_one(name: str, raw_root: Path, out_root: Path) -> None:
    raw, model_type, objective, patch = RELEASES[name]
    src = raw_root / raw
    ck = torch.load(src / "last.ckpt", map_location="cpu", weights_only=False, mmap=True)
    sd = ck["state_dict"]
    tensors = convert(sd, objective)

    config = {"model_type": model_type, "objective": objective, "patch_size": list(patch),
              "embed_dim": 864, "strata_version": "0.1.0"}
    if objective != "mae":
        config["joint_dim"] = 768
        config["default_scoring"] = "i2t"
        config["text"] = {"base_model": KOS_BASE, "base_revision": KOS_BASE_REVISION,
                          "adapter_subfolder": "text_adapter", "embed_dim": TEXT_DIM,
                          "max_length": MAX_LENGTH, "pooling": "mean", "bidirectional": True}
    if objective == "infonce":
        config["logit_scale"] = round(float(sd["model.logit_scale"].clamp(max=MAX_LOGIT_SCALE).exp()), 6)
    if model_type == "strata-mr":
        config["study_fusion"] = "mean"

    model = _KINDS[model_type](config)
    model.load_state_dict(tensors, strict=True)            # refuse a folder that will not load

    dst = out_root / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, str(dst / "model.safetensors"), metadata={"format": "pt"})

    if objective != "mae":
        lora = lora_tensors(sd)
        adapter = src / "kos_adapter"
        with safe_open(str(adapter / "adapter_model.safetensors"), "pt") as f:
            if set(f.keys()) != set(lora):
                raise RuntimeError(f"{name}: kos_adapter keys differ from the checkpoint LoRA")
            diff = max(float((f.get_tensor(k).float() - v).abs().max()) for k, v in lora.items())
        print(f"[{name}] kos_adapter vs checkpoint LoRA: {len(lora)} tensors, max |diff| {diff:.3g}")
        if diff != 0.0:
            raise RuntimeError(f"{name}: kos_adapter differs from the checkpoint LoRA")
        td = dst / "text_adapter"
        td.mkdir()
        save_file(lora, str(td / "adapter_model.safetensors"), metadata={"format": "pt"})
        acfg = json.loads((adapter / "adapter_config.json").read_text())
        if acfg["base_model_name_or_path"] != KOS_BASE:
            raise RuntimeError(f"{name}: adapter base {acfg['base_model_name_or_path']}")
        acfg["revision"] = KOS_BASE_REVISION
        (td / "adapter_config.json").write_text(json.dumps(acfg, indent=2, sort_keys=True) + "\n")
        for f in ADAPTER_FILES[1:]:
            shutil.copyfile(adapter / f, td / f)

    kept = {V + "backbone.down_projection.proj.weight", V + "backbone.down_projection.proj.bias",
            V + "backbone.eva.norm.weight", V + "backbone.eva.norm.bias", V + "enc_cls_offset",
            V + "projector.weight", V + "projector.bias"}
    kept |= {k for k in sd if k.startswith(V + "backbone.eva.blocks.")}
    kept |= {"model." + k for k in tensors if not k.startswith(("encoder.", "projector."))}
    n = sum(v.numel() for v in tensors.values())
    print(f"[{name}] {len(tensors)} tensors, {n:,} parameters; dropped groups: {dropped(sd, kept)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", nargs="*", choices=list(RELEASES))
    a = ap.parse_args()
    for name in a.only or RELEASES:
        export_one(name, a.raw, a.out)


if __name__ == "__main__":
    main()
