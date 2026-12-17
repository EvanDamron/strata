"""Weight-free checks: save/load round trip, preprocessing geometry, MR forward shapes (CPU)."""
import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import strata
from strata import preprocessing as pp

MR_VL = {"model_type": "strata-mr", "objective": "levljepa", "patch_size": [16, 16, 16],
         "embed_dim": 864, "joint_dim": 768, "default_scoring": "i2t", "study_fusion": "mean",
         "text": {"base_model": "x", "base_revision": None, "embed_dim": 2560}}


def _save(tmp_path, config):
    model = strata.models._KINDS[config["model_type"]](config).eval()
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(tmp_path / "model.safetensors"))
    return model


def test_round_trip_and_mr_shapes(tmp_path):
    torch.manual_seed(0)
    ref = _save(tmp_path, MR_VL)
    model = strata.from_pretrained(str(tmp_path))
    assert isinstance(model, strata.StrataMR)
    with pytest.raises(ValueError):
        strata.StrataCT.from_pretrained(str(tmp_path))
    rng = np.random.default_rng(0)
    vol = strata.from_array(rng.random((150, 170, 24), np.float32), (1.0, 1.0, 5.0), "LPS")
    grid = model.encode_tokens(vol)
    assert grid.tokens.shape == (10, 11, 6, 864)          # ceil(150/16), ceil(170/16), 24 slices / pz 4
    assert torch.equal(grid.tokens, ref.encode_tokens(vol).tokens)
    assert model.encode_study([vol, vol]).shape == (1, 768)
    assert model.encode_study([vol], scoring="sym").shape == (1, 1536)


def test_ct_geometry():
    hu = np.full((100, 120, 300), -1000.0, np.float32)
    hu[20:80, 20:100, 10:290] = 40.0
    vol = strata.from_array(hu, (1.5, 1.5, 1.5), "LPS")
    values, aff = pp.ct_resample(vol)
    assert tuple(values.shape) == (75, 90, 225)
    x, _ = pp.ct_center_crop(values, aff)
    assert tuple(x.shape) == (1, 1, 192, 192, 192) and float(x.min()) >= -1 and float(x.max()) <= 1
    origins = pp.ct_tiles(values, pp.ct_body_mask(values))
    assert len(origins) == 2 and set(origins[:, 2] % 8) == {origins[0, 2] % 8}
