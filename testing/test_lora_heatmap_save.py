"""Heatmaps written from the in-memory LoRA export and captured base norms."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
from toolkit.lora_base_norms import (
    ASSISTANT_BASE_ERROR,
    AMBIGUOUS_BASE_ERROR,
    BaseNormSnapshot,
    ProjectionNorm,
    capture_dense_projection_norms,
    capture_loaded_base,
    dense_fro_rms,
    resolve_base_snapshot,
    underscore_module_alias,
)
from toolkit.lora_heatmap import (
    compute_lora_heatmap,
    delete_paired_heatmap,
    read_safetensors_header,
    save_lora_checkpoint,
    score_lora_tensors,
)


def _pair(prefix, down, up, alpha=None):
    tensors = {
        f"{prefix}.lora_down.weight": down,
        f"{prefix}.lora_up.weight": up,
    }
    if alpha is not None:
        tensors[f"{prefix}.alpha"] = alpha
    return tensors


def _network(base, **config):
    return SimpleNamespace(
        network_config=SimpleNamespace(
            type=config.get("type", "lora"),
            linear_alpha=config.get("alpha", 4.0),
            network_kwargs=config.get("kwargs", {}),
        ),
        base_model_ref=lambda: base,
    )


def _base(norms, **flags):
    main = BaseNormSnapshot(
        reference=flags.get("reference", "D:/models/z-image"),
        path=flags.get("path", "D:/models/z-image"),
        source="name_or_path",
        verified_snapshot=True,
        norms=norms,
        error=flags.get("error"),
    )
    cache = {"main": main}
    sampling = flags.get("sampling_snapshot")
    if sampling is not None:
        cache["sampling"] = sampling
    return SimpleNamespace(
        arch=flags.get("arch", "zimage"),
        model_config=SimpleNamespace(
            name_or_path=flags.get("reference", "D:/models/z-image"),
            sampling_name_or_path=flags.get("sampling_path"),
            assistant_lora_path=None,
            accuracy_recovery_adapter=None,
            qtype="bf16",
        ),
        _heatmap_train_config=SimpleNamespace(
            turbo_teacher_weight=flags.get("teacher", False),
            turbo_lora=flags.get("turbo_lora", False),
        ),
        _train_on_turbo=flags.get("live_turbo", flags.get("teacher", False)),
        _heatmap_base_norms=cache,
    )


def _read_sidecar(folder, save_id):
    with open(os.path.join(folder, ".heatmaps", f"{save_id}.json"), "r", encoding="utf-8") as handle:
        return json.load(handle)


def test_in_memory_score_matches_file_score(tmp_path):
    down = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    up = torch.tensor([[1.0, 0.0], [0.5, 0.0], [0.0, 1.0]])
    alpha = torch.tensor(2.0)
    prefix = "diffusion_model.layers.0.attention.to_q"
    tensors = _pair(prefix, down, up, alpha)
    path = os.path.join(tmp_path, "lora.safetensors")
    save_file(tensors, path, metadata={"training_info": json.dumps({"step": 4, "epoch": 1})})
    from_file = compute_lora_heatmap(path)
    from_memory = score_lora_tensors(
        tensors,
        metadata={"training_info": json.dumps({"step": 4, "epoch": 1})},
        filename="lora.safetensors",
        path=path,
        mtime_ms=from_file["file"]["mtime_ms"],
    )
    assert from_memory["metrics"] == from_file["metrics"]
    assert from_memory["rows"] == from_file["rows"]
    assert from_memory["file"]["step"] == 4


def test_save_publishes_checkpoint_bound_heatmap_without_reopening_tensors(tmp_path, monkeypatch):
    def fail_open(*_args, **_kwargs):
        raise AssertionError("heatmap save reopened a tensor file")

    monkeypatch.setattr("toolkit.lora_heatmap.safe_open", fail_open)
    down = torch.eye(2)
    up = torch.eye(2)
    prefix = "diffusion_model.layers.0.attention.to_q"
    weight = torch.ones(2, 2)
    fro, rms = dense_fro_rms(weight)
    norms = {"layers.0.attention.to_q": ProjectionNorm(fro, rms, 2, 2)}
    path = os.path.join(tmp_path, "job_000000001.safetensors")
    save_id = save_lora_checkpoint(
        _pair(prefix, down, up, torch.tensor(2.0)),
        path,
        {"training_info": json.dumps({"step": 1, "epoch": 0})},
        _network(_base(norms)),
    )
    header = read_safetensors_header(path)
    assert header["__metadata__"]["aitk_heatmap_id"] == save_id
    document = _read_sidecar(tmp_path, save_id)
    assert document["schema"] == 1
    assert document["checkpoint"]["save_id"] == save_id
    assert document["error"] is None
    heatmap = document["heatmap"]
    assert heatmap["file"]["step"] == 1
    assert heatmap["metrics"]["relative_update"][0][0] == pytest.approx(100.0 * heatmap["metrics"]["frobenius"][0][0] / fro)
    assert heatmap["base_rms"][0][0] == pytest.approx(rms)
    assert heatmap["base"]["source"] == "name_or_path"
    assert heatmap["base"]["config_source"] == "loaded_weights"
    assert heatmap["base_error"] is None


def test_peft_rslora_scale_and_native_alpha_ignores_spec(tmp_path):
    down = torch.ones(4, 2)
    up = torch.ones(3, 4)
    prefix = "diffusion_model.layers.1.attention.to_v"
    path = os.path.join(tmp_path, "peft.safetensors")
    network = _network(_base({}), type="peft", alpha=4.0, kwargs={"use_rslora": True})
    tensors = {
        f"{prefix}.lora_A.weight": down,
        f"{prefix}.lora_B.weight": up,
    }
    save_lora_checkpoint(tensors, path, None, network)
    saved = compute_lora_heatmap(path, {"alpha": 4.0, "use_rslora": True})
    assert saved["metrics"]["frobenius"][0][0] == pytest.approx(
        float(torch.linalg.norm((up.float() @ down.float()) * (4.0 / 2.0)))
    )

    native = os.path.join(tmp_path, "native.safetensors")
    save_lora_checkpoint(_pair(prefix, down, up, torch.tensor(8.0)), native, None, network)
    native_score = compute_lora_heatmap(native)
    assert native_score["metrics"]["frobenius"][0][0] == pytest.approx(
        float(torch.linalg.norm((up.float() @ down.float()) * (8.0 / 4.0)))
    )


def test_unsupported_format_keeps_the_checkpoint_and_records_the_error(tmp_path):
    path = os.path.join(tmp_path, "dora.safetensors")
    tensors = _pair("diffusion_model.layers.0.attention.to_q", torch.ones(2, 2), torch.ones(2, 2), torch.tensor(1.0))
    tensors["diffusion_model.layers.0.attention.to_q.lora_magnitude_vector"] = torch.ones(2)
    save_id = save_lora_checkpoint(tensors, path, None, _network(_base({})))
    assert os.path.isfile(path)
    document = _read_sidecar(tmp_path, save_id)
    assert document["heatmap"] is None
    assert "DoRA" in document["error"]


def test_replacement_drops_the_previous_sidecar(tmp_path):
    path = os.path.join(tmp_path, "job.safetensors")
    tensors = _pair("diffusion_model.layers.0.attention.to_q", torch.eye(2), torch.eye(2), torch.tensor(1.0))
    first = save_lora_checkpoint(tensors, path, None, _network(_base({})))
    second = save_lora_checkpoint(tensors, path, None, _network(_base({})))
    names = os.listdir(os.path.join(tmp_path, ".heatmaps"))
    assert names == [f"{second}.json"]
    assert first != second
    with safe_open(path, framework="pt", device="cpu") as handle:
        assert handle.metadata()["aitk_heatmap_id"] == second


def test_failed_weight_write_leaves_no_sidecar(tmp_path, monkeypatch):
    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("safetensors.torch.save_file", boom)
    path = os.path.join(tmp_path, "job.safetensors")
    tensors = _pair("diffusion_model.layers.0.attention.to_q", torch.eye(2), torch.eye(2))
    with pytest.raises(OSError, match="disk full"):
        save_lora_checkpoint(tensors, path, None, _network(_base({})))
    assert not os.path.exists(os.path.join(tmp_path, ".heatmaps"))


def test_sidecar_write_failure_keeps_the_checkpoint(tmp_path, monkeypatch):
    def boom(*_args, **_kwargs):
        raise OSError("heatmap disk")

    monkeypatch.setattr("toolkit.lora_heatmap._atomic_json", boom)
    path = os.path.join(tmp_path, "job.safetensors")
    tensors = _pair("diffusion_model.layers.0.attention.to_q", torch.eye(2), torch.eye(2), torch.tensor(1.0))
    save_lora_checkpoint(tensors, path, None, _network(_base({})))
    assert os.path.isfile(path)
    assert not os.path.exists(os.path.join(tmp_path, ".heatmaps"))


def test_delete_paired_heatmap_and_rotated_save(tmp_path):
    path = os.path.join(tmp_path, "job_000000001.safetensors")
    tensors = _pair("diffusion_model.layers.0.attention.to_q", torch.eye(2), torch.eye(2), torch.tensor(1.0))
    save_id = save_lora_checkpoint(tensors, path, None, _network(_base({})))
    yaml_path = os.path.join(tmp_path, "job_000000001.yaml")
    with open(yaml_path, "w", encoding="utf-8") as handle:
        handle.write("a: 1\n")
    BaseSDTrainProcess._remove_save_item(None, path)
    assert not os.path.exists(path)
    assert not os.path.exists(yaml_path)
    assert not os.path.exists(os.path.join(tmp_path, ".heatmaps", f"{save_id}.json"))


def test_old_checkpoint_is_not_backfilled(tmp_path):
    path = os.path.join(tmp_path, "legacy.safetensors")
    save_file(_pair("diffusion_model.layers.0.attention.to_q", torch.eye(2), torch.eye(2)), path)
    assert read_safetensors_header(path).get("__metadata__") is None
    delete_paired_heatmap(path)
    assert not os.path.exists(os.path.join(tmp_path, ".heatmaps"))


def test_rename_keeps_the_save_id(tmp_path):
    path = os.path.join(tmp_path, "old_000000002.safetensors")
    tensors = _pair("diffusion_model.layers.0.attention.to_q", torch.eye(2), torch.eye(2), torch.tensor(1.0))
    save_id = save_lora_checkpoint(tensors, path, None, _network(_base({})))
    renamed = os.path.join(tmp_path, "new_000000002.safetensors")
    os.replace(path, renamed)
    header = read_safetensors_header(renamed)
    assert header["__metadata__"]["aitk_heatmap_id"] == save_id
    assert os.path.isfile(os.path.join(tmp_path, ".heatmaps", f"{save_id}.json"))


def test_sampling_snapshot_follows_the_active_base():
    main_norm = {"layers.0.attention.to_q": ProjectionNorm(10.0, 1.0, 2, 2)}
    sampling = BaseNormSnapshot("D:/turbo", "D:/turbo", "sampling_name_or_path", True, {
        "layers.0.attention.to_q": ProjectionNorm(4.0, 0.5, 2, 2)
    }, None)
    teacher = _base(main_norm, teacher=True, sampling_path="D:/turbo", sampling_snapshot=sampling)
    plain = _base(main_norm, sampling_path="D:/turbo", sampling_snapshot=sampling)
    assert resolve_base_snapshot(_network(teacher)).reference == "D:/turbo"
    assert resolve_base_snapshot(_network(plain)).reference == "D:/models/z-image"
    same_path = _base(main_norm, teacher=True, sampling_path="D:/models/z-image", sampling_snapshot=sampling)
    assert resolve_base_snapshot(_network(same_path)).reference == "D:/models/z-image"


def test_ambiguous_turbo_flags_block_relative_metrics(tmp_path):
    base = _base({}, teacher=True, turbo_lora=True, sampling_path="D:/turbo")
    path = os.path.join(tmp_path, "job.safetensors")
    tensors = _pair("diffusion_model.layers.0.attention.to_q", torch.eye(2), torch.eye(2), torch.tensor(1.0))
    save_id = save_lora_checkpoint(tensors, path, None, _network(base))
    heatmap = _read_sidecar(tmp_path, save_id)["heatmap"]
    assert heatmap["base_error"] == AMBIGUOUS_BASE_ERROR
    assert heatmap["metrics"]["relative_update"] == [[None]]
    assert heatmap["metrics"]["frobenius"][0][0] is not None


def test_wrong_shape_and_unmatched_base_are_empty_cells(tmp_path):
    norms = {"layers.0.attention.to_q": ProjectionNorm(3.0, 1.0, 4, 4)}
    path = os.path.join(tmp_path, "job.safetensors")
    tensors = _pair("diffusion_model.layers.0.attention.to_q", torch.eye(2), torch.eye(2), torch.tensor(1.0))
    tensors.update(_pair("diffusion_model.layers.0.attention.to_k", torch.eye(2), torch.eye(2), torch.tensor(1.0)))
    save_id = save_lora_checkpoint(tensors, path, None, _network(_base(norms)))
    heatmap = _read_sidecar(tmp_path, save_id)["heatmap"]
    assert heatmap["base_error"] == "No LoRA module matched a base weight"
    assert heatmap["metrics"]["relative_update"] == [[None, None]]


def test_underscore_module_alias_strips_the_trainer_prefix():
    assert underscore_module_alias("lora_transformer__inner_dit_layers_0_attention_to_q") == "layers_0_attention_to_q"
    assert underscore_module_alias("lora_unet__inner_dit_layers_0_attention_to_out_0") == "layers_0_attention_to_out_0"
    assert (
        underscore_module_alias("lora_transformer__inner_dit_noise_refiner_1_attention_to_v")
        == "noise_refiner_1_attention_to_v"
    )
    assert underscore_module_alias("lora_transformer_layers_0_attention_to_q") == "layers_0_attention_to_q"
    assert underscore_module_alias("diffusion_model.layers.0.attention.to_q") is None
    assert underscore_module_alias("lora_te_layers_0_attention_to_q") == "lora_te_layers_0_attention_to_q"


def test_trainer_underscore_keys_match_canonical_norms_and_the_active_base(tmp_path):
    main_norm = {
        "layers.0.attention.to_q": ProjectionNorm(10.0, 1.0, 2, 2),
        "layers.0.attention.to_out.0": ProjectionNorm(8.0, 0.5, 2, 2),
    }
    sampling = BaseNormSnapshot(
        "D:/turbo",
        "D:/turbo",
        "sampling_name_or_path",
        True,
        {"layers.0.attention.to_q": ProjectionNorm(4.0, 0.25, 2, 2)},
        None,
    )
    prefix = "lora_transformer__inner_dit_layers_0_attention_to_q"
    out_prefix = "lora_unet__inner_dit_layers_0_attention_to_out_0"
    tensors = _pair(prefix, torch.eye(2), torch.eye(2), torch.tensor(2.0))
    tensors.update(_pair(out_prefix, torch.eye(2), torch.eye(2), torch.tensor(2.0)))
    path = os.path.join(tmp_path, "job.safetensors")
    save_id = save_lora_checkpoint(tensors, path, None, _network(_base(main_norm)))
    heatmap = _read_sidecar(tmp_path, save_id)["heatmap"]
    assert heatmap["base_error"] is None
    assert heatmap["base_rms"][0][heatmap["cols"].index("attention_to_q")] == pytest.approx(1.0)
    assert heatmap["base_rms"][0][heatmap["cols"].index("attention_to_out_0")] == pytest.approx(0.5)
    q_fro = heatmap["metrics"]["frobenius"][0][heatmap["cols"].index("attention_to_q")]
    assert heatmap["metrics"]["relative_update"][0][heatmap["cols"].index("attention_to_q")] == pytest.approx(
        100.0 * q_fro / 10.0
    )

    turbo_path = os.path.join(tmp_path, "turbo.safetensors")
    turbo_id = save_lora_checkpoint(
        _pair(prefix, torch.eye(2), torch.eye(2), torch.tensor(2.0)),
        turbo_path,
        None,
        _network(_base(main_norm, teacher=True, sampling_path="D:/turbo", sampling_snapshot=sampling)),
    )
    turbo = _read_sidecar(tmp_path, turbo_id)["heatmap"]
    assert turbo["base"]["source"] == "sampling_name_or_path"
    assert turbo["base_rms"][0][0] == pytest.approx(0.25)
    assert turbo["metrics"]["relative_update"][0][0] == pytest.approx(100.0 * turbo["metrics"]["frobenius"][0][0] / 4.0)


def test_collapsed_underscore_alias_does_not_pick_a_norm(tmp_path):
    norms = {
        "layers.0.a.b": ProjectionNorm(3.0, 1.0, 2, 2),
        "layers.0.a_b": ProjectionNorm(9.0, 2.0, 2, 2),
    }
    path = os.path.join(tmp_path, "job.safetensors")
    save_id = save_lora_checkpoint(
        _pair("lora_transformer_layers_0_a_b", torch.eye(2), torch.eye(2), torch.tensor(1.0)),
        path,
        None,
        _network(_base(norms)),
    )
    heatmap = _read_sidecar(tmp_path, save_id)["heatmap"]
    assert heatmap["metrics"]["relative_update"] == [[None]]
    assert heatmap["base_rms"] == [[None]]
    assert heatmap["base_error"] is None
    assert heatmap["metrics"]["frobenius"][0][0] is not None


def test_header_length_is_bounded(tmp_path):
    path = os.path.join(tmp_path, "huge.safetensors")
    with open(path, "wb") as handle:
        handle.write((10**12).to_bytes(8, "little"))
    assert read_safetensors_header(path) is None


def test_dense_norm_matches_full_reduction_and_skips_nonfinite():
    generator = torch.Generator().manual_seed(3)
    weight = torch.randn(200, 3000, generator=generator, dtype=torch.bfloat16)
    fro, rms = dense_fro_rms(weight)
    reference = torch.linalg.norm(weight.detach().float())
    assert fro == pytest.approx(float(reference), rel=1e-4)
    assert rms == pytest.approx(fro / (200 * 3000) ** 0.5, rel=1e-4)
    zeros = torch.zeros(4, 4)
    assert dense_fro_rms(zeros) == (0.0, 0.0)
    bad = torch.ones(4, 4)
    bad[0, 0] = float("nan")
    assert dense_fro_rms(bad) is None


def test_collapsed_projection_names_are_ambiguous():
    module = nn.Linear(2, 2, bias=False)
    first = nn.Parameter(torch.ones(2, 2))
    second = nn.Parameter(torch.full((2, 2), 2.0))
    module.named_parameters = lambda *args, **kwargs: iter(
        [("layers.0.proj.weight", first), ("_inner_dit.layers.0.proj.weight", second)]
    )
    norms = capture_dense_projection_norms(module)
    assert norms["layers.0.proj"].ambiguous is True


def test_assistant_and_recovery_skip_the_scan(monkeypatch):
    scanned = []
    monkeypatch.setattr(
        "toolkit.lora_base_norms.capture_dense_projection_norms",
        lambda module: scanned.append(module) or {},
    )
    module = nn.Linear(2, 2, bias=False)
    model = SimpleNamespace(
        model_config=SimpleNamespace(
            assistant_lora_path="D:/assistant.safetensors",
            accuracy_recovery_adapter=None,
            qtype="bf16",
        )
    )
    capture_loaded_base(model, "main", module, "D:/models/z-image", "name_or_path")
    assert scanned == []
    assert model._heatmap_base_norms["main"].error == ASSISTANT_BASE_ERROR

    model.model_config.assistant_lora_path = None
    model.model_config.qtype = "qfloat8|D:/ara.safetensors"
    capture_loaded_base(model, "sampling", module, "D:/turbo", "sampling_name_or_path")
    assert scanned == []
    assert model._heatmap_base_norms["sampling"].error == ASSISTANT_BASE_ERROR


def test_non_writing_rank_does_not_capture(monkeypatch):
    monkeypatch.setenv("RANK", "1")
    model = SimpleNamespace(model_config=SimpleNamespace(assistant_lora_path=None, accuracy_recovery_adapter=None, qtype="bf16"))
    capture_loaded_base(model, "main", nn.Linear(2, 2, bias=False), "D:/models/z-image", "name_or_path")
    assert not hasattr(model, "_heatmap_base_norms")


def test_plain_quantization_still_captures_dense_weights():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 3, bias=False)

    model = SimpleNamespace(
        model_config=SimpleNamespace(assistant_lora_path=None, accuracy_recovery_adapter=None, qtype="float8")
    )
    capture_loaded_base(model, "main", Block(), "D:/models/z-image", "name_or_path")
    snapshot = model._heatmap_base_norms["main"]
    assert snapshot.error is None
    assert snapshot.norms["proj"].out_features == 3
    assert snapshot.norms["proj"].in_features == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required to measure capture memory")
def test_cuda_capture_does_not_clone_the_matrix():
    weight = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    measured = dense_fro_rms(weight)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    assert measured is not None
    assert peak - before < 4 * 1024 * 1024


def test_zimage_captures_before_quantize_and_assistant(monkeypatch):
    from extensions_built_in.diffusion_models.z_image import z_image as zimage_mod

    order = []
    module = nn.Sequential(nn.Linear(4, 3, bias=False))

    def fake_pretrained(*_args, **_kwargs):
        order.append("load")
        return module

    def fake_quantize(model, _transformer):
        order.append("quantize")
        assert "main" in model._heatmap_base_norms

    def fake_adapter(self, _transformer):
        order.append("assistant")
        assert "main" in self._heatmap_base_norms

    monkeypatch.setattr(zimage_mod.ZImageTransformer2DModel, "from_pretrained", staticmethod(fake_pretrained))
    monkeypatch.setattr(zimage_mod, "quantize_model", fake_quantize)
    monkeypatch.setattr(zimage_mod.ZImageModel, "load_training_adapter", fake_adapter)
    model = zimage_mod.ZImageModel.__new__(zimage_mod.ZImageModel)
    model.model_config = SimpleNamespace(
        quantize=True,
        assistant_lora_path="D:/assistant.safetensors",
        accuracy_recovery_adapter=None,
        qtype="bf16",
        low_vram=False,
        layer_offloading=False,
        layer_offloading_transformer_percent=0,
        name_or_path="D:/models/z-image",
        extras_name_or_path="D:/models/z-image",
    )
    model.torch_dtype = torch.float32
    model.device_torch = torch.device("cpu")
    model.print_and_status_update = lambda *_args, **_kwargs: None
    model._load_transformer("D:/models/z-image")
    assert order == ["load", "assistant", "quantize"]
    assert model._heatmap_base_norms["main"].error == ASSISTANT_BASE_ERROR


def test_zimage_sampling_capture_uses_the_sampling_reference(monkeypatch):
    from extensions_built_in.diffusion_models.z_image import z_image as zimage_mod
    module = nn.Linear(2, 2, bias=False)
    monkeypatch.setattr(zimage_mod, "load_zimage_transformer_from_shards", lambda *_args, **_kwargs: module)
    monkeypatch.setattr(zimage_mod, "quantize_model", lambda *_args, **_kwargs: None)
    model = zimage_mod.ZImageModel.__new__(zimage_mod.ZImageModel)
    model.model_config = SimpleNamespace(
        quantize=True,
        sampling_name_or_path="D:/turbo",
        name_or_path="D:/base",
        assistant_lora_path=None,
        accuracy_recovery_adapter=None,
        qtype="bf16",
    )
    model.torch_dtype = torch.float32
    model.device_torch = torch.device("cpu")
    model.print_and_status_update = lambda *_args, **_kwargs: None
    loaded = model._load_sampling_transformer()
    assert loaded is module
    snapshot = model._heatmap_base_norms["sampling"]
    assert snapshot.source == "sampling_name_or_path"
    assert snapshot.reference == "D:/turbo"
    assert snapshot.error is None


def test_diffsynth_loader_captures_before_quantize(monkeypatch):
    import extensions_built_in.diffusion_models.z_image_diffsynth.loader as loader

    order = []
    module = nn.Linear(2, 2, bias=False)

    def load_mode(*args, **_kwargs):
        order.append(("load", args[5]))
        return module, True

    def quantize(base, _module):
        order.append(("quantize", tuple(base._heatmap_base_norms)))

    class _Passthrough(nn.Module):
        def to(self, *_args, **_kwargs):
            return self

    monkeypatch.setattr(loader, "_ensure_diffsynth_path", lambda: None)
    monkeypatch.setattr(loader, "_load_transformer_by_mode", load_mode)
    monkeypatch.setattr(loader, "quantize_model", quantize)
    monkeypatch.setattr(loader.AutoTokenizer, "from_pretrained", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(loader.Qwen3ForCausalLM, "from_pretrained", lambda *_args, **_kwargs: _Passthrough())
    monkeypatch.setattr(loader.AutoencoderKL, "from_pretrained", lambda *_args, **_kwargs: _Passthrough())
    monkeypatch.setattr(loader, "DiffSynthVAEWrapper", lambda *_args, **_kwargs: object())
    base = SimpleNamespace(
        model_config=SimpleNamespace(assistant_lora_path=None, accuracy_recovery_adapter=None, qtype="float8")
    )
    loader.load_components(
        "D:/base",
        None,
        dtype=torch.float32,
        device=torch.device("cpu"),
        sampling_transformer_path="D:/turbo",
        quantize_transformer=True,
        base_model=base,
        loader_mode="diffusers",
    )
    assert order[0] == ("load", "sampling transformer")
    assert order[1][0] == "quantize"
    assert "sampling" in order[1][1]
    assert order[2] == ("load", "transformer")
    assert order[3][0] == "quantize"
    assert "main" in order[3][1]


def test_wan_split_writes_one_heatmap_per_emitted_file(tmp_path):
    from extensions_built_in.diffusion_models.wan22.wan22_14b_model import Wan2214bModel

    high = "diffusion_model.transformer_1.blocks.0.attn.to_q"
    low = "diffusion_model.transformer_2.blocks.0.attn.to_q"
    state = {}
    state.update(_pair(high, torch.eye(2), torch.eye(2), torch.tensor(1.0)))
    state.update(_pair(low, torch.eye(2) * 2, torch.eye(2), torch.tensor(1.0)))
    model = SimpleNamespace(
        network=_network(_base({}, arch="wan22")),
        train_high_noise=True,
        train_low_noise=True,
    )
    model.network.network_config.split_multistage_loras = True
    output = os.path.join(tmp_path, "wan.safetensors")
    Wan2214bModel.save_lora(model, state, output, {})
    emitted = [name for name in os.listdir(tmp_path) if name.endswith(".safetensors")]
    assert sorted(emitted) == ["wan_high_noise.safetensors", "wan_low_noise.safetensors"]
    ids = set()
    for name in emitted:
        header = read_safetensors_header(os.path.join(tmp_path, name))
        save_id = header["__metadata__"]["aitk_heatmap_id"]
        ids.add(save_id)
        document = _read_sidecar(tmp_path, save_id)
        assert document["error"] is None
        assert document["heatmap"]["base_error"].startswith("base norms are not supported")
    assert len(ids) == 2
