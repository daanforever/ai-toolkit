"""rsLoRA scale for native LoRA, PEFT, and PEFT-DoRA."""

import math
from types import SimpleNamespace

import pytest
import torch

from extensions_built_in.diffusion_models.z_image_diffsynth.test_lora_param_groups import (
    Attention,
    _InnerDiTStub,
    _StubBaseModel,
    _UnetWrapperStub,
)
from extensions_built_in.diffusion_models.z_image_diffsynth.test_runtime_linear_alpha import (
    _create_db,
    _stored_alpha,
    _trainer,
)
from extensions_built_in.diffusion_models.z_image_diffsynth.trainer import (
    ZImageDiffSynthTrainer,
)
from extensions_built_in.sd_trainer.DiffusionTrainer import DiffusionTrainer
from toolkit.lora_special import (
    LoRASpecialNetwork,
    lora_effective_alpha,
    lora_scale,
    read_use_rslora,
)
from toolkit.peft_network import PeftNetwork


class _TextEncoder(torch.nn.Module):
    def __init__(self, d=4):
        super().__init__()
        self.block = Attention(d)

    def forward(self, x):
        return self.block(x)


class _DummyTextEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()


class UNet2DConditionModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = torch.nn.Conv2d(4, 4, kernel_size=3, padding=1)
        self.conv_out = torch.nn.Conv2d(4, 4, kernel_size=3, padding=1)

        class LoRACompatibleLinear(torch.nn.Linear):
            pass

        class LoRACompatibleConv(torch.nn.Conv2d):
            pass

        self.block = torch.nn.Module()
        self.block.linear = LoRACompatibleLinear(8, 8)
        self.block.conv = LoRACompatibleConv(4, 4, kernel_size=1)


def _config(use_rslora, *, network_type="lora"):
    kwargs = {}
    if use_rslora is not None:
        kwargs["use_rslora"] = use_rslora
    return SimpleNamespace(network_kwargs=kwargs, type=network_type)


def _native(rank, alpha, use_rslora, network_type="lora"):
    return LoRASpecialNetwork(
        text_encoder=_DummyTextEncoder(),
        unet=UNet2DConditionModel(),
        train_text_encoder=False,
        train_unet=True,
        lora_dim=rank,
        alpha=alpha,
        multiplier=1.0,
        network_type=network_type,
        network_config=_config(use_rslora, network_type=network_type),
        target_lin_modules=LoRASpecialNetwork.UNET_TARGET_REPLACE_MODULE,
        target_conv_modules=LoRASpecialNetwork.UNET_TARGET_REPLACE_MODULE_CONV2D_3X3,
    )


def _register(network):
    for module in network.unet_loras:
        network.add_module(module.lora_name, module)


def _linear(network):
    for module in network.unet_loras:
        if isinstance(module.lora_down, torch.nn.Linear):
            return module
    raise AssertionError("no linear LoRA")


def _peft(network_type, rank, alpha, use_rslora, *, with_text_encoder=False):
    dit = _InnerDiTStub(d=4, n_blocks=1, n_noise_refiner=0, n_context_refiner=0)
    wrapper = _UnetWrapperStub(dit)
    text_encoder = _TextEncoder() if with_text_encoder else None
    return PeftNetwork(
        text_encoder=text_encoder,
        unet=wrapper,
        multiplier=1.0,
        lora_dim=rank,
        alpha=alpha,
        train_unet=True,
        train_text_encoder=with_text_encoder,
        network_type=network_type,
        network_config=_config(use_rslora, network_type=network_type),
        base_model=_StubBaseModel(),
        target_lin_modules=["ZImageTransformerBlock"],
    )


def _used_peft_adapter(network):
    """A LoRA the stub forward actually runs (q/k are built but unused)."""
    for adapter in network.unet_loras:
        if adapter.lora_name.endswith("$$w2"):
            return adapter
    raise AssertionError("no feed-forward w2 adapter")


def _peft_scales(network):
    scales = []
    for adapter in network.unet_loras:
        scales.append(float(adapter.layer.scaling["default"]))
    for adapter in network.text_encoder_loras:
        scales.append(float(adapter.layer.scaling["default"]))
    return scales


@pytest.mark.parametrize("rank", [4, 16, 64])
@pytest.mark.parametrize("alpha_equal", [True, False])
def test_lora_scale_formula(rank, alpha_equal):
    alpha = rank if alpha_equal else rank / 2
    assert lora_scale(alpha, rank, False) == pytest.approx(alpha / rank)
    assert lora_scale(alpha, rank, True) == pytest.approx(alpha / math.sqrt(rank))
    assert lora_effective_alpha(alpha, rank, False) == pytest.approx(alpha)
    assert lora_effective_alpha(alpha, rank, True) == pytest.approx(alpha * math.sqrt(rank))
    assert lora_effective_alpha(alpha, rank, True) / rank == pytest.approx(
        lora_scale(alpha, rank, True)
    )


@pytest.mark.parametrize("value", ["true", 1, 1.0, None])
def test_use_rslora_rejects_non_bool(value):
    config = SimpleNamespace(network_kwargs={"use_rslora": value})
    with pytest.raises(ValueError, match="must be a bool"):
        read_use_rslora(config, "lora")


def test_use_rslora_defaults_false():
    assert read_use_rslora(None, "lora") is False
    assert read_use_rslora(SimpleNamespace(network_kwargs={}), "lora") is False
    assert read_use_rslora(SimpleNamespace(network_kwargs={"use_rslora": False}), "lokr") is False


@pytest.mark.parametrize("network_type", ["lokr", "lorm", "dora"])
def test_unsupported_network_type_raises(network_type):
    with pytest.raises(ValueError, match="not supported"):
        _native(4, 4, True, network_type=network_type)


@pytest.mark.parametrize("rank,alpha", [(16, 16), (16, 8), (4, 4), (64, 32), (1, 8)])
def test_native_scale_and_saved_alpha(rank, alpha):
    enabled = _native(rank, alpha, True)
    disabled = _native(rank, alpha, False)
    omitted = _native(rank, alpha, None)
    assert enabled.unet_loras
    assert enabled.alpha == alpha
    assert enabled.use_rslora is True
    for module in enabled.unet_loras:
        assert module.use_rslora is True
        assert module.scale == pytest.approx(alpha / math.sqrt(rank))
        assert float(module.alpha.item()) == pytest.approx(alpha * math.sqrt(rank))
        assert module.alpha.dtype == torch.float32
        assert float(module.alpha.item()) / module.lora_dim == pytest.approx(module.scale)
    for module in disabled.unet_loras:
        assert module.use_rslora is False
        assert module.scale == pytest.approx(alpha / rank)
        assert float(module.alpha.item()) == pytest.approx(alpha)
    for left, right in zip(disabled.unet_loras, omitted.unet_loras):
        assert left.scale == right.scale
        assert float(left.alpha.item()) == float(right.alpha.item())


def test_native_forward_uses_rslora_scale():
    network = _native(16, 16, True)
    module = _linear(network)
    with torch.no_grad():
        module.lora_down.weight.normal_()
        module.lora_up.weight.normal_()
    inputs = torch.randn(2, module.lora_down.in_features)
    with torch.no_grad():
        raw = module.lora_up(module.lora_down(inputs))
        output = module._call_forward(inputs)
    assert module.scale == pytest.approx(4.0)
    assert torch.allclose(output, raw * 4.0)


def test_native_zero_alpha_means_rank():
    network = _native(16, 0, True)
    module = _linear(network)
    assert network.alpha == 0
    assert module.scale == pytest.approx(math.sqrt(16))
    assert float(module.alpha.item()) == pytest.approx(16 * math.sqrt(16))


def test_native_merge_and_extract_follow_rslora_scale():
    network = _native(16, 16, True)
    module = _linear(network)
    with torch.no_grad():
        module.lora_down.weight.normal_()
        module.lora_up.weight.normal_()
    base = module.org_module[0].weight.detach().float().clone()
    up = module.lora_up.weight.detach().float().clone()
    down = module.lora_down.weight.detach().float().clone()
    module.merge_in(1.0)
    merged = module.org_module[0].weight.detach().float()
    assert torch.allclose(merged, base + (up @ down) * 4.0)

    module.extract_weight("existing")
    rank = module.lora_dim
    stored = float(module.alpha.detach().float().reshape(()))
    assert stored / rank == pytest.approx(math.sqrt(rank))
    scale = module.scale
    scale = float(scale.detach().reshape(())) if torch.is_tensor(scale) else float(scale)
    assert scale == pytest.approx(math.sqrt(rank))


def test_native_bf16_weights_stay_finite():
    network = _native(16, 16, True)
    module = _linear(network)
    with torch.no_grad():
        module.lora_down.weight.copy_(torch.randn_like(module.lora_down.weight))
        module.lora_up.weight.copy_(torch.randn_like(module.lora_up.weight))
        module.lora_down.weight.data = module.lora_down.weight.data.to(torch.bfloat16)
        module.lora_up.weight.data = module.lora_up.weight.data.to(torch.bfloat16)
    inputs = torch.randn(2, module.lora_down.in_features, dtype=torch.bfloat16)
    with torch.no_grad():
        output = module._call_forward(inputs)
    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()


def test_native_save_load_roundtrip_and_old_checkpoint():
    source = _native(16, 16, True)
    _register(source)
    module = _linear(source)
    with torch.no_grad():
        module.lora_down.weight.normal_()
        module.lora_up.weight.normal_()
    saved = source.get_state_dict(dtype=torch.float32)
    alpha_values = [value for key, value in saved.items() if key.endswith("alpha")]
    assert alpha_values
    assert all(float(value.reshape(())) == pytest.approx(64.0) for value in alpha_values)

    target = _native(16, 16, True)
    _register(target)
    target.load_weights(saved)
    loaded = _linear(target)
    assert loaded.scale == pytest.approx(4.0)
    assert float(loaded.alpha.item()) == pytest.approx(64.0)
    assert torch.allclose(loaded.lora_down.weight.float(), module.lora_down.weight.float())

    plain = _native(16, 16, False)
    _register(plain)
    old = {key: value.detach().clone() for key, value in plain.state_dict().items()}
    for key in list(old):
        if key.endswith("alpha"):
            old[key] = torch.tensor(16, dtype=torch.int64)
    resumed = _native(16, 16, True)
    _register(resumed)
    resumed.load_state_dict(old, strict=False)
    resumed_module = _linear(resumed)
    assert resumed_module.alpha.dtype == torch.float32
    assert float(resumed_module.alpha.item()) == pytest.approx(16.0)
    assert resumed_module.scale == pytest.approx(4.0)

    state = {key: value.detach().clone() for key, value in resumed.state_dict().items()}

    def super_load(self, path):
        assert path == "old.safetensors"
        self.network.load_state_dict(state, strict=False)

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(DiffusionTrainer, "load_weights", super_load)
        trainer = _trainer("unused", resumed, ui=False)
        trainer.network_config = SimpleNamespace(linear_alpha=16)
        ZImageDiffSynthTrainer.load_weights(trainer, "old.safetensors")
    finally:
        monkeypatch.undo()
    assert float(resumed_module.alpha.item()) == pytest.approx(64.0)
    assert resumed_module.scale == pytest.approx(4.0)


def test_sampling_network_has_the_same_scale():
    main = _native(16, 16, True)
    sampling = _native(16, 16, True)
    sampling.share_parameters_with(main)
    assert sampling.unet_loras[0].lora_down.weight is main.unet_loras[0].lora_down.weight
    for left, right in zip(main.unet_loras, sampling.unet_loras):
        assert left.scale == right.scale
        assert float(left.alpha.item()) == float(right.alpha.item())


def test_runtime_linear_alpha_uses_rslora(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "extensions_built_in.diffusion_models.z_image_diffsynth.trainer.print_acc",
        lambda *args, **kwargs: None,
    )
    main = _native(16, 16, True)
    sampling = _native(16, 16, True)
    sampling.share_parameters_with(main)
    db = _create_db(tmp_path / "rslora.db", 4)
    trainer = _trainer(db, main, sampling=sampling)
    lines = []
    monkeypatch.setattr(
        "extensions_built_in.diffusion_models.z_image_diffsynth.trainer.print_acc",
        lambda *args, **kwargs: lines.append(" ".join(str(arg) for arg in args)),
    )
    trainer.apply_runtime_linear_alpha()
    for network in (main, sampling):
        assert network.alpha == 4
        for module in network.unet_loras:
            assert module.scale == pytest.approx(4 / math.sqrt(module.lora_dim))
            assert float(module.alpha.item()) == pytest.approx(
                4 * math.sqrt(module.lora_dim)
            )
    assert _stored_alpha(db) is None
    assert any("runtime linear_alpha from UI/DB: 4" in line for line in lines)

    from extensions_built_in.diffusion_models.z_image_diffsynth.test_runtime_linear_alpha import (
        _write_alpha,
    )

    _write_alpha(db, 4)
    trainer.apply_runtime_linear_alpha()
    assert [line.strip() for line in lines if "runtime linear_alpha" in line] == [
        "runtime linear_alpha from UI/DB: 4"
    ]


def test_runtime_linear_alpha_rejects_peft(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "extensions_built_in.diffusion_models.z_image_diffsynth.trainer.print_acc",
        lambda *args, **kwargs: None,
    )
    network = _peft("peft", 4, 4, True)
    db = _create_db(tmp_path / "peft.db", 8)
    trainer = _trainer(db, network)
    with pytest.raises(ValueError, match="network.type lora"):
        trainer.apply_runtime_linear_alpha()
    assert _stored_alpha(db) == 8.0


def test_native_train_step_updates_both_matrices():
    network = _native(16, 16, True)
    module = _linear(network)
    with torch.no_grad():
        module.lora_down.weight.normal_()
        module.lora_up.weight.normal_()
    before_down = module.lora_down.weight.detach().clone()
    before_up = module.lora_up.weight.detach().clone()
    inputs = torch.randn(2, module.lora_down.in_features)
    loss = module._call_forward(inputs).float().pow(2).mean()
    assert torch.isfinite(loss)
    optimizer = torch.optim.SGD([module.lora_down.weight, module.lora_up.weight], lr=0.1)
    loss.backward()
    optimizer.step()
    assert not torch.equal(module.lora_down.weight, before_down)
    assert not torch.equal(module.lora_up.weight, before_up)


@pytest.mark.parametrize("network_type", ["peft", "peft_dora"])
@pytest.mark.parametrize("rank,alpha", [(4, 4), (16, 16), (16, 8), (64, 32)])
def test_peft_scaling(network_type, rank, alpha):
    enabled = _peft(network_type, rank, alpha, True, with_text_encoder=True)
    disabled = _peft(network_type, rank, alpha, False)
    assert enabled.use_rslora is True
    assert enabled.peft_model.peft_config["default"].use_rslora is True
    assert enabled.te_peft_model.peft_config["default"].use_rslora is True
    assert disabled.peft_model.peft_config["default"].use_rslora is False
    expected = alpha / math.sqrt(rank)
    assert _peft_scales(enabled)
    assert all(scale == pytest.approx(expected) for scale in _peft_scales(enabled))
    assert all(scale == pytest.approx(alpha / rank) for scale in _peft_scales(disabled))
    saved = enabled.get_state_dict(dtype=torch.float32)
    assert saved
    assert not any(key.endswith("alpha") for key in saved)


def test_peft_sampling_scale_matches_and_weights_train():
    main = _peft("peft", 16, 16, True)
    sampling = _peft("peft", 16, 16, True)
    assert _peft_scales(main) == _peft_scales(sampling)
    sampling.share_parameters_with(main)
    adapter = _used_peft_adapter(main)
    layer = adapter.layer
    with torch.no_grad():
        layer.lora_A["default"].weight.normal_()
        layer.lora_B["default"].weight.normal_()
    before_a = layer.lora_A["default"].weight.detach().clone()
    before_b = layer.lora_B["default"].weight.detach().clone()
    main.is_active = True
    inputs = torch.randn(1, 4, 4)
    loss = main.peft_model(inputs).float().pow(2).mean()
    assert torch.isfinite(loss)
    optimizer = torch.optim.SGD(main.parameters(), lr=0.05)
    loss.backward()
    optimizer.step()
    assert not torch.equal(layer.lora_A["default"].weight, before_a)
    assert not torch.equal(layer.lora_B["default"].weight, before_b)
    assert _used_peft_adapter(sampling).layer.lora_A["default"].weight is layer.lora_A["default"].weight
    saved = main.get_state_dict(dtype=torch.float32)
    restored = _peft("peft", 16, 16, True)
    restored.load_weights(saved)
    restored_layer = _used_peft_adapter(restored).layer
    assert torch.allclose(
        restored_layer.lora_A["default"].weight,
        layer.lora_A["default"].weight,
    )
    assert restored_layer.scaling["default"] == pytest.approx(4.0)


def test_peft_dora_train_step_is_finite():
    network = _peft("peft_dora", 16, 16, True)
    layer = _used_peft_adapter(network).layer
    with torch.no_grad():
        layer.lora_A["default"].weight.normal_()
        layer.lora_B["default"].weight.normal_()
    before_a = layer.lora_A["default"].weight.detach().clone()
    before_b = layer.lora_B["default"].weight.detach().clone()
    network.is_active = True
    loss = network.peft_model(torch.randn(1, 4, 4)).float().pow(2).mean()
    assert torch.isfinite(loss)
    optimizer = torch.optim.SGD(network.parameters(), lr=0.05)
    loss.backward()
    optimizer.step()
    assert not torch.equal(layer.lora_A["default"].weight, before_a)
    assert not torch.equal(layer.lora_B["default"].weight, before_b)
    assert float(layer.scaling["default"]) == pytest.approx(4.0)
