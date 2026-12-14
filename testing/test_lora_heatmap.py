"""Heatmap metrics for kohya-style LoRA safetensors files."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from toolkit.lora_heatmap import (
    METRIC_BALANCE,
    METRIC_EFFECTIVE_RANK,
    METRIC_FROBENIUS,
    METRIC_NAMES,
    METRIC_STABLE_RANK,
    UnsupportedLoRAFormat,
    compute_base_norms,
    compute_lora_heatmap,
)

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPT = os.path.join(_REPO, "toolkit", "lora_heatmap.py")
_FLOWER = os.path.join(_REPO, "temp", "flower.safetensors")


def _save(path, tensors, metadata=None):
    save_file(tensors, path, metadata=metadata)


def _pair(prefix, down, up, alpha=None):
    tensors = {
        f"{prefix}.lora_down.weight": down,
        f"{prefix}.lora_up.weight": up,
    }
    if alpha is not None:
        tensors[f"{prefix}.alpha"] = alpha
    return tensors


def _brute_frobenius(down, up, scale):
    matrix_down = down.float()
    matrix_up = up.float()
    total = torch.zeros((), dtype=torch.float32)
    chunk = 256
    for start in range(0, matrix_down.shape[1], chunk):
        piece = matrix_up @ matrix_down[:, start : start + chunk]
        total = total + torch.sum(piece * piece)
    return float(scale * torch.sqrt(total))


def _brute_ranks(down, up):
    product = up.float() @ down.float()
    sigmas = torch.linalg.svdvals(product)
    sigma_max = sigmas.max()
    stable = float(torch.sum(sigmas * sigmas) / (sigma_max * sigma_max))
    probs = sigmas / torch.sum(sigmas)
    probs = probs[probs > 0]
    effective = float(torch.exp(-torch.sum(probs * torch.log(probs))))
    return stable, effective


def test_metrics_match_direct_product(tmp_path):
    generator = torch.Generator().manual_seed(7)
    down = torch.randn(4, 8, generator=generator, dtype=torch.float32)
    up = torch.randn(6, 4, generator=generator, dtype=torch.float32)
    alpha = torch.tensor(8.0)
    path = str(tmp_path / "lora.safetensors")
    _save(
        path,
        _pair("lora_unet__inner_dit_layers_0_attention_to_q", down, up, alpha),
        metadata={"training_info": json.dumps({"step": 12, "epoch": 3})},
    )

    payload = compute_lora_heatmap(path)
    assert payload["rows"] == ["layers_0"]
    assert payload["cols"] == ["attention_to_q"]
    assert payload["file"]["step"] == 12
    assert payload["file"]["epoch"] == 3

    scale = 8.0 / 4.0
    assert payload["metrics"][METRIC_FROBENIUS][0][0] == pytest.approx(_brute_frobenius(down, up, scale))
    stable, effective = _brute_ranks(down, up)
    assert payload["metrics"][METRIC_STABLE_RANK][0][0] == pytest.approx(stable, rel=1e-4, abs=1e-4)
    assert payload["metrics"][METRIC_EFFECTIVE_RANK][0][0] == pytest.approx(effective, rel=1e-4, abs=1e-4)
    assert 1.0 <= payload["metrics"][METRIC_STABLE_RANK][0][0] <= 4.0 + 1e-4
    assert 1.0 <= payload["metrics"][METRIC_EFFECTIVE_RANK][0][0] <= 4.0 + 1e-4
    assert payload["metrics"][METRIC_BALANCE][0][0] == pytest.approx(
        float(torch.linalg.norm(up.float()) / torch.linalg.norm(down.float()))
    )


def test_bf16_matches_direct_product(tmp_path):
    generator = torch.Generator().manual_seed(3)
    down = torch.randn(4, 8, generator=generator).to(torch.bfloat16)
    up = torch.randn(5, 4, generator=generator).to(torch.bfloat16)
    path = str(tmp_path / "bf16.safetensors")
    _save(path, _pair("lora_unet__blocks_1_to_v", down, up, torch.tensor(4.0, dtype=torch.bfloat16)))
    payload = compute_lora_heatmap(path)
    scale = 1.0
    assert payload["metrics"][METRIC_FROBENIUS][0][0] == pytest.approx(
        _brute_frobenius(down, up, scale), rel=1e-5, abs=1e-5
    )


def test_rank_smaller_than_factors_uses_product_svd(tmp_path):
    generator = torch.Generator().manual_seed(11)
    down = torch.randn(4, 3, generator=generator)
    up = torch.randn(2, 4, generator=generator)
    path = str(tmp_path / "thin.safetensors")
    _save(path, _pair("lora_unet__layers_0_mlp", down, up, torch.tensor(4.0)))
    payload = compute_lora_heatmap(path)
    stable, effective = _brute_ranks(down, up)
    assert payload["metrics"][METRIC_STABLE_RANK][0][0] == pytest.approx(stable, rel=1e-4, abs=1e-4)
    assert payload["metrics"][METRIC_EFFECTIVE_RANK][0][0] == pytest.approx(effective, rel=1e-4, abs=1e-4)


def test_zero_up_nulls_ratio_and_ranks(tmp_path):
    down = torch.randn(4, 6)
    up = torch.zeros(6, 4)
    path = str(tmp_path / "zero.safetensors")
    _save(path, _pair("lora_unet__layers_0_to_q", down, up, torch.tensor(4.0)))
    payload = compute_lora_heatmap(path)
    assert payload["metrics"][METRIC_FROBENIUS][0][0] == pytest.approx(0.0, abs=1e-8)
    assert payload["metrics"][METRIC_BALANCE][0][0] is None
    assert payload["metrics"][METRIC_STABLE_RANK][0][0] is None
    assert payload["metrics"][METRIC_EFFECTIVE_RANK][0][0] is None


def test_missing_alpha_uses_unit_scale(tmp_path):
    generator = torch.Generator().manual_seed(5)
    down = torch.randn(2, 3, generator=generator)
    up = torch.randn(3, 2, generator=generator)
    path = str(tmp_path / "noalpha.safetensors")
    _save(path, _pair("lora_unet__layers_0_to_k", down, up, alpha=None))
    payload = compute_lora_heatmap(path)
    assert payload["metrics"][METRIC_FROBENIUS][0][0] == pytest.approx(_brute_frobenius(down, up, 1.0))


def test_zero_alpha_uses_unit_scale(tmp_path):
    down = torch.eye(2)
    up = torch.eye(2)
    path = str(tmp_path / "zeroalpha.safetensors")
    _save(path, _pair("lora_unet__layers_0_to_q", down, up, torch.tensor(0.0)))
    payload = compute_lora_heatmap(path)
    assert payload["metrics"][METRIC_FROBENIUS][0][0] == pytest.approx(_brute_frobenius(down, up, 1.0))


def test_key_without_layer_index_is_one_row(tmp_path):
    down = torch.randn(2, 3)
    up = torch.randn(3, 2)
    path = str(tmp_path / "nolayer.safetensors")
    _save(path, _pair("lora_te_text_model", down, up, torch.tensor(2.0)))
    payload = compute_lora_heatmap(path)
    assert payload["rows"] == ["other"]
    assert payload["cols"] == ["lora_te_text_model"]


def test_missing_cells_and_block_names(tmp_path):
    generator = torch.Generator().manual_seed(9)
    tensors = {}
    tensors.update(
        _pair(
            "lora_unet__inner_dit_layers_0_attention_to_q",
            torch.randn(2, 4, generator=generator),
            torch.randn(4, 2, generator=generator),
            torch.tensor(2.0),
        )
    )
    tensors.update(
        _pair(
            "lora_unet__inner_dit_layers_1_attention_to_k",
            torch.randn(2, 4, generator=generator),
            torch.randn(4, 2, generator=generator),
            torch.tensor(2.0),
        )
    )
    tensors.update(
        _pair(
            "lora_unet__inner_dit_noise_refiner_1_attention_to_v",
            torch.randn(2, 4, generator=generator),
            torch.randn(4, 2, generator=generator),
            torch.tensor(2.0),
        )
    )
    tensors.update(
        _pair(
            "diffusion_model.layers.2.attention.to_out.0",
            torch.randn(2, 4, generator=generator),
            torch.randn(4, 2, generator=generator),
            torch.tensor(2.0),
        )
    )
    path = str(tmp_path / "grid.safetensors")
    _save(path, tensors)
    payload = compute_lora_heatmap(path)
    assert payload["rows"] == ["layers_0", "layers_1", "layers_2", "noise_refiner_1"]
    assert payload["cols"] == ["attention_to_k", "attention_to_out_0", "attention_to_q", "attention_to_v"]
    frobenius = payload["metrics"][METRIC_FROBENIUS]
    assert frobenius[0][2] is not None
    assert frobenius[0][0] is None
    assert frobenius[1][0] is not None
    assert frobenius[2][1] is not None
    assert frobenius[3][3] is not None


def _ab_pair(prefix, down, up, alpha=None):
    tensors = {
        f"{prefix}.lora_A.weight": down,
        f"{prefix}.lora_B.weight": up,
    }
    if alpha is not None:
        tensors[f"{prefix}.alpha"] = alpha
    return tensors


def _assert_same_metrics(left, right):
    for name in METRIC_NAMES:
        assert left["metrics"][name][0][0] == pytest.approx(right["metrics"][name][0][0])


def test_ab_names_match_down_up_when_scale_is_known(tmp_path):
    generator = torch.Generator().manual_seed(19)
    down = torch.randn(4, 8, generator=generator)
    up = torch.randn(6, 4, generator=generator)
    alpha = torch.tensor(8.0)
    prefix = "diffusion_model.layers.0.attention.to_q"
    down_path = str(tmp_path / "down.safetensors")
    ab_path = str(tmp_path / "ab.safetensors")
    _save(down_path, _pair(prefix, down, up, alpha))
    _save(ab_path, _ab_pair(prefix, down, up, alpha))

    down_payload = compute_lora_heatmap(down_path, {"alpha": 1.0, "use_rslora": True})
    ab_payload = compute_lora_heatmap(ab_path, {"alpha": 1.0, "use_rslora": True})
    assert set(down_payload["metrics"]) == set(METRIC_NAMES)
    _assert_same_metrics(down_payload, ab_payload)
    assert down_payload["metrics"][METRIC_FROBENIUS][0][0] == pytest.approx(_brute_frobenius(down, up, 8.0 / 4.0))


def test_ab_without_alpha_uses_configured_scale_and_rslora(tmp_path):
    generator = torch.Generator().manual_seed(21)
    down = torch.randn(4, 5, generator=generator)
    up = torch.randn(7, 4, generator=generator)
    prefix = "diffusion_model.layers.1.attention.to_v"
    path = str(tmp_path / "ab.safetensors")
    _save(path, _ab_pair(prefix, down, up))

    unknown = compute_lora_heatmap(path)
    assert unknown["metrics"][METRIC_FROBENIUS][0][0] is None
    assert unknown["metrics"][METRIC_BALANCE][0][0] is not None
    assert unknown["metrics"][METRIC_STABLE_RANK][0][0] is not None

    scaled = compute_lora_heatmap(path, {"alpha": 16.0, "use_rslora": False})
    assert scaled["metrics"][METRIC_FROBENIUS][0][0] == pytest.approx(_brute_frobenius(down, up, 16.0 / 4.0))

    stabilized = compute_lora_heatmap(path, {"alpha": 16.0, "use_rslora": True})
    assert stabilized["metrics"][METRIC_FROBENIUS][0][0] == pytest.approx(
        _brute_frobenius(down, up, 16.0 / math.sqrt(4.0))
    )
    assert stabilized["metrics"][METRIC_STABLE_RANK][0][0] == pytest.approx(
        scaled["metrics"][METRIC_STABLE_RANK][0][0]
    )


def test_down_up_scale_fallback_ignores_scale_spec(tmp_path):
    down = torch.randn(2, 3)
    up = torch.randn(3, 2)
    path = str(tmp_path / "down.safetensors")
    _save(path, _pair("diffusion_model.layers.0.attention.to_k", down, up))
    payload = compute_lora_heatmap(path, {"alpha": 32.0, "use_rslora": True})
    assert payload["metrics"][METRIC_FROBENIUS][0][0] == pytest.approx(_brute_frobenius(down, up, 1.0))


def test_conflicting_factor_names_are_rejected(tmp_path):
    path = str(tmp_path / "both.safetensors")
    _save(
        path,
        {
            "diffusion_model.layers.0.attention.to_q.lora_down.weight": torch.randn(2, 3),
            "diffusion_model.layers.0.attention.to_q.lora_A.weight": torch.randn(2, 3),
            "diffusion_model.layers.0.attention.to_q.lora_up.weight": torch.randn(3, 2),
        },
    )
    with pytest.raises(ValueError, match="conflicting LoRA factor names"):
        compute_lora_heatmap(path)


def test_dora_keys_are_rejected(tmp_path):
    path = str(tmp_path / "dora.safetensors")
    tensors = _ab_pair("diffusion_model.layers.0.attention.to_q", torch.randn(2, 3), torch.randn(3, 2))
    tensors["diffusion_model.layers.0.attention.to_q.lora_magnitude_vector"] = torch.randn(3)
    _save(path, tensors)
    with pytest.raises(UnsupportedLoRAFormat, match="DoRA"):
        compute_lora_heatmap(path)


def test_other_peft_keys_are_rejected(tmp_path):
    path = str(tmp_path / "bias.safetensors")
    _save(path, {"diffusion_model.layers.0.attention.to_q.lora_A.bias": torch.randn(4)})
    with pytest.raises(UnsupportedLoRAFormat, match="lora_A"):
        compute_lora_heatmap(path)


def test_lokr_keys_are_rejected(tmp_path):
    path = str(tmp_path / "lokr.safetensors")
    _save(path, {"lycoris_transformer_blocks_0_attn.lokr_w1": torch.randn(4, 4)})
    with pytest.raises(UnsupportedLoRAFormat, match="LoKr"):
        compute_lora_heatmap(path)


def test_conv_weights_are_rejected(tmp_path):
    path = str(tmp_path / "conv.safetensors")
    _save(
        path,
        _pair(
            "lora_unet__layers_0_conv",
            torch.randn(4, 3, 3, 3),
            torch.randn(8, 4, 1, 1),
            torch.tensor(4.0),
        ),
    )
    with pytest.raises(UnsupportedLoRAFormat, match="Conv"):
        compute_lora_heatmap(path)


def test_cli_prints_json_and_errors(tmp_path):
    path = str(tmp_path / "lora.safetensors")
    _save(path, _pair("lora_unet__layers_0_to_q", torch.eye(2), torch.eye(2), torch.tensor(2.0)))
    ok = subprocess.run([sys.executable, _SCRIPT, path], capture_output=True, text=True, check=False)
    assert ok.returncode == 0, ok.stderr
    payload = json.loads(ok.stdout)
    assert payload["rows"] == ["layers_0"]
    assert set(payload["metrics"]) == set(METRIC_NAMES)

    bad = subprocess.run(
        [sys.executable, _SCRIPT, str(tmp_path / "missing.safetensors")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 1
    assert bad.stderr.strip() != ""

    usage = subprocess.run([sys.executable, _SCRIPT], capture_output=True, text=True, check=False)
    assert usage.returncode == 2

    corrupt = tmp_path / "corrupt.safetensors"
    corrupt.write_bytes(b"not a safetensors file")
    failed = subprocess.run([sys.executable, _SCRIPT, str(corrupt)], capture_output=True, text=True, check=False)
    assert failed.returncode == 1
    assert failed.stderr.strip() != ""


def _base_spec(root):
    return {"reference": str(root), "revision": None, "arch": "zimage"}


def _save_single_base(root, tensors):
    transformer = root / "transformer"
    transformer.mkdir(parents=True)
    _save(str(transformer / "diffusion_pytorch_model.safetensors"), tensors)


def _lora_for(prefix, down, up, alpha=None, ab=False):
    return _ab_pair(prefix, down, up, alpha) if ab else _pair(prefix, down, up, alpha)


def test_base_norms_match_dense_reference(tmp_path):
    generator = torch.Generator().manual_seed(31)
    down = torch.randn(4, 6, generator=generator)
    up = torch.randn(5, 4, generator=generator)
    weight = torch.randn(5, 6, generator=generator)
    prefix = "diffusion_model.layers.0.attention.to_q"
    lora = str(tmp_path / "lora.safetensors")
    _save(lora, _pair(prefix, down, up, torch.tensor(8.0)))
    _save_single_base(tmp_path / "base", {"layers.0.attention.to_q.weight": weight})

    norms = compute_base_norms(lora, _base_spec(tmp_path / "base"))
    score = compute_lora_heatmap(lora)
    base_norm = float(torch.linalg.norm(weight.float()))
    assert norms["base_error"] is None
    assert norms["base_norm"][0][0] == pytest.approx(base_norm)
    assert norms["base_rms"][0][0] == pytest.approx(base_norm / math.sqrt(weight.numel()))
    assert 100.0 * score["metrics"][METRIC_FROBENIUS][0][0] / norms["base_norm"][0][0] == pytest.approx(
        100.0 * _brute_frobenius(down, up, 8.0 / 4.0) / base_norm
    )


def test_base_norms_bf16_zero_update_and_zero_base(tmp_path):
    down = torch.randn(2, 4)
    up = torch.zeros(3, 2)
    weight = torch.randn(3, 4).to(torch.bfloat16)
    zero = torch.zeros(3, 4)
    lora = str(tmp_path / "lora.safetensors")
    tensors = {}
    tensors.update(_pair("diffusion_model.layers.0.attention.to_q", down, up, torch.tensor(2.0)))
    tensors.update(_pair("diffusion_model.layers.1.attention.to_k", down.clone(), torch.eye(3, 2), torch.tensor(2.0)))
    _save(lora, tensors)
    _save_single_base(
        tmp_path / "base",
        {
            "layers.0.attention.to_q.weight": weight,
            "layers.1.attention.to_k.weight": zero,
        },
    )
    norms = compute_base_norms(lora, _base_spec(tmp_path / "base"))
    score = compute_lora_heatmap(lora)
    q = score["cols"].index("attention_to_q")
    k = score["cols"].index("attention_to_k")
    stored = float(torch.linalg.norm(weight.float()))
    assert norms["base_norm"][0][q] == pytest.approx(stored, rel=1e-5, abs=1e-5)
    assert norms["base_rms"][0][q] == pytest.approx(stored / math.sqrt(weight.numel()), rel=1e-5, abs=1e-5)
    assert score["metrics"][METRIC_FROBENIUS][0][q] == pytest.approx(0.0, abs=1e-8)
    assert norms["base_norm"][1][k] == pytest.approx(0.0, abs=1e-8)
    assert norms["base_rms"][1][k] == pytest.approx(0.0, abs=1e-8)


def test_base_norms_indexed_shards(tmp_path):
    generator = torch.Generator().manual_seed(33)
    q_weight = torch.randn(4, 5, generator=generator)
    w1_weight = torch.randn(6, 5, generator=generator)
    down = torch.randn(2, 5, generator=generator)
    lora = str(tmp_path / "lora.safetensors")
    tensors = {}
    tensors.update(_ab_pair("diffusion_model.layers.0.attention.to_q", down, torch.randn(4, 2, generator=generator)))
    tensors.update(
        _ab_pair(
            "transformer._inner_dit.layers.0.feed_forward.w1",
            down.clone(),
            torch.randn(6, 2, generator=generator),
        )
    )
    _save(lora, tensors)
    transformer = tmp_path / "base" / "transformer"
    transformer.mkdir(parents=True)
    _save(str(transformer / "shard-a.safetensors"), {"layers.0.attention.to_q.weight": q_weight})
    _save(str(transformer / "shard-b.safetensors"), {"layers.0.feed_forward.w1.weight": w1_weight})
    index = {
        "metadata": {"total_size": 1},
        "weight_map": {
            "layers.0.attention.to_q.weight": "shard-a.safetensors",
            "layers.0.feed_forward.w1.weight": "shard-b.safetensors",
        },
    }
    (transformer / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    norms = compute_base_norms(lora, {"reference": str(tmp_path / "base"), "arch": "zimage_diffsynth"})
    q = norms["cols"].index("attention_to_q")
    w1 = norms["cols"].index("feed_forward_w1")
    assert norms["base_error"] is None
    assert norms["base_norm"][0][q] == pytest.approx(float(torch.linalg.norm(q_weight.float())))
    assert norms["base_norm"][0][w1] == pytest.approx(float(torch.linalg.norm(w1_weight.float())))


def test_base_norms_unmatched_wrong_shape_ambiguous_and_nonfinite(tmp_path):
    down = torch.randn(2, 4)
    up = torch.randn(3, 2)
    good = torch.randn(3, 4)
    other = torch.randn(3, 4) + 3
    lora = str(tmp_path / "lora.safetensors")
    _save(lora, _pair("lora_unet__layers_0_attention_to_q", down, up, torch.tensor(2.0)))
    _save_single_base(tmp_path / "underscore", {"layers.0.attention.to_q.weight": good})
    missed = compute_base_norms(lora, _base_spec(tmp_path / "underscore"))
    assert missed["base_norm"][0][0] is None
    assert missed["base_error"] == "No LoRA module matched a base weight"

    dotted = str(tmp_path / "dotted.safetensors")
    prefix = "diffusion_model.layers.0.attention.to_q"
    _save(dotted, _pair(prefix, down, up, torch.tensor(2.0)))
    _save_single_base(tmp_path / "shape", {"layers.0.attention.to_q.weight": torch.randn(3, 3)})
    wrong = compute_base_norms(dotted, _base_spec(tmp_path / "shape"))
    assert wrong["base_norm"][0][0] is None
    assert wrong["base_error"] == "No LoRA module matched a base weight"

    _save_single_base(
        tmp_path / "ambiguous",
        {
            "layers.0.attention.to_q.weight": good,
            "diffusion_model.layers.0.attention.to_q.weight": other,
        },
    )
    ambiguous = compute_base_norms(dotted, _base_spec(tmp_path / "ambiguous"))
    assert ambiguous["base_norm"][0][0] is None
    assert ambiguous["base_error"] is None
    assert ambiguous["base_path"]

    _save_single_base(
        tmp_path / "nan",
        {"layers.0.attention.to_q.weight": torch.tensor([[float("nan"), 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])},
    )
    nonfinite = compute_base_norms(dotted, _base_spec(tmp_path / "nan"))
    assert nonfinite["base_norm"][0][0] is None
    assert nonfinite["base_rms"][0][0] is None
    assert nonfinite["base_error"] is None


def test_quantized_base_and_missing_checkpoint(tmp_path):
    lora = str(tmp_path / "lora.safetensors")
    prefix = "diffusion_model.layers.0.attention.to_q"
    _save(lora, _pair(prefix, torch.randn(2, 3), torch.randn(4, 2), torch.tensor(2.0)))
    _save_single_base(
        tmp_path / "float8",
        {"layers.0.attention.to_q.weight": torch.zeros(4, 3, dtype=torch.float8_e4m3fn)},
    )
    quantized = compute_base_norms(lora, _base_spec(tmp_path / "float8"))
    assert quantized["base_norm"][0][0] is None
    assert "quantized" in quantized["base_error"]

    missing = compute_base_norms(lora, {"reference": str(tmp_path / "absent"), "arch": "zimage"})
    assert missing["base_path"] is None
    assert "not found" in missing["base_error"]

    unsupported = compute_base_norms(lora, {"reference": str(tmp_path), "arch": "flux"})
    assert "not supported" in unsupported["base_error"]


def test_base_norms_cli(tmp_path):
    lora = str(tmp_path / "lora.safetensors")
    weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    _save(
        lora,
        _ab_pair("diffusion_model.layers.0.attention.to_q", torch.eye(2, 4), torch.eye(3, 2)),
    )
    _save_single_base(tmp_path / "base", {"layers.0.attention.to_q.weight": weight})
    spec = json.dumps(_base_spec(tmp_path / "base"))
    done = subprocess.run(
        [sys.executable, _SCRIPT, "--base-norms", lora, spec],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    payload = json.loads(done.stdout)
    assert payload["base_norm"][0][0] == pytest.approx(float(torch.linalg.norm(weight)))
    assert "relative_update" not in payload

    usage = subprocess.run(
        [sys.executable, _SCRIPT, lora, spec],
        capture_output=True,
        text=True,
        check=False,
    )
    assert usage.returncode == 2


@pytest.mark.skipif(not os.path.isfile(_FLOWER), reason="temp/flower.safetensors is not present")
def test_flower_reference_file():
    payload = compute_lora_heatmap(_FLOWER)
    assert len(payload["rows"]) == 30
    assert payload["rows"][0] == "layers_0"
    assert payload["rows"][-1] == "layers_29"
    assert len(payload["cols"]) == 7
    assert payload["file"]["step"] == 10
    for name in METRIC_NAMES:
        matrix = payload["metrics"][name]
        assert len(matrix) == 30
        assert all(len(row) == 7 for row in matrix)
        for row in matrix:
            for value in row:
                assert value is not None and math.isfinite(value)
                if name in (METRIC_STABLE_RANK, METRIC_EFFECTIVE_RANK):
                    assert 1.0 <= value <= 16.0 + 1e-3

    from safetensors import safe_open

    checked = 0
    with safe_open(_FLOWER, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if not key.endswith(".lora_down.weight"):
                continue
            module = key[: -len(".lora_down.weight")]
            down = handle.get_tensor(key)
            up = handle.get_tensor(f"{module}.lora_up.weight")
            alpha = handle.get_tensor(f"{module}.alpha")
            rank = int(down.shape[0])
            scale = float(alpha.float().reshape(())) / float(rank)
            layer_index, col_name = module.split("layers_", 1)[1].split("_", 1)
            row_name = f"layers_{layer_index}"
            i = payload["rows"].index(row_name)
            j = payload["cols"].index(col_name)
            assert payload["metrics"][METRIC_FROBENIUS][i][j] == pytest.approx(
                _brute_frobenius(down, up, scale), rel=1e-4, abs=1e-5
            )
            assert rank == 16
            checked += 1
            if checked == 3:
                break
    assert checked == 3
