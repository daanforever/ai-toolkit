"""
CPU unit tests for Z-Image DiffSynth train/sample DiT residency.

No real model weights. Run from repo root:
  venv\\Scripts\\python.exe -m pytest extensions_built_in/diffusion_models/z_image_diffsynth/test_dit_residency.py -q
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

def _fake_trainer_init(
    self,
    process_id,
    job,
    config,
    *,
    content_or_style: str = "balanced",
    timestep_type: str = "turbo_prior",
    sampling_name_or_path=None,
    **kwargs,
):
    self.config = config
    self.progress_bar = None
    self.print = lambda *a, **k: None
    mk = dict((config.get("model", {}) or {}).get("model_kwargs", {}) or {})
    sampling = sampling_name_or_path
    if sampling is None:
        sampling = (config.get("model", {}) or {}).get("sampling_name_or_path")
    self.model_config = SimpleNamespace(
        model_kwargs=mk,
        sampling_name_or_path=sampling,
        low_vram=False,
    )
    self.train_config = SimpleNamespace(
        noise_scheduler="placeholder",
        num_train_timesteps=None,
        loss_type=None,
        timestep_type=timestep_type,
        content_or_style=content_or_style,
        linear_timesteps=False,
        linear_timesteps2=False,
        snr_gamma=1.0,
        min_snr_gamma=1.0,
        dtype="bf16",
        do_prior_divergence=False,
        timestep_weighting="none",
        train_turbo=False,
        pred_scaler=1.0,
        match_noise_norm=False,
    )
    self.writer = None
    self.logger = MagicMock()
    self.accelerator = SimpleNamespace(is_main_process=True)
    self.step_num = 0
    self.sd = SimpleNamespace(_sampling_transformer=None)


def _patch_diffusion_trainer_init(
    monkeypatch,
    *,
    content_or_style: str = "balanced",
    timestep_type: str = "turbo_prior",
    sampling_name_or_path=None,
):
    from extensions_built_in.sd_trainer.DiffusionTrainer import DiffusionTrainer

    def _init(self, process_id, job, config, **kwargs):
        _fake_trainer_init(
            self,
            process_id,
            job,
            config,
            content_or_style=content_or_style,
            timestep_type=timestep_type,
            sampling_name_or_path=sampling_name_or_path,
            **kwargs,
        )

    monkeypatch.setattr(DiffusionTrainer, "__init__", _init)


def _base_cfg(*, use_diffsynth_training_loop: bool = False, sampling_path="/tmp/turbo"):
    return {
        "model": {
            "sampling_name_or_path": sampling_path,
            "model_kwargs": {
                "use_diffsynth_training_loop": use_diffsynth_training_loop,
            },
        }
    }


def _mark_dit_pair():
    """Paired base/sampling DiTs that record which forward ran."""

    class _MarkDit(nn.Module):
        def __init__(self, name):
            super().__init__()
            self.name = name
            self.w = nn.Parameter(torch.ones(1), requires_grad=True)
            self.in_channels = 16

        def forward(self, latent_list, timestep, text_embeds, return_dict=False):
            b = len(latent_list)
            h, w = latent_list[0].shape[-2], latent_list[0].shape[-1]
            c = latent_list[0].shape[0]
            scale = 2.0 if self.name == "sampling" else 1.0
            outs = [torch.ones(c, 1, h, w) * scale for _ in range(b)]
            return (outs,)

    calls = []
    base = _MarkDit("base")
    sampling = _MarkDit("sampling")
    orig_base_fwd = base.forward
    orig_samp_fwd = sampling.forward

    def _wrap(name, orig):
        def _fn(*args, **kwargs):
            calls.append(name)
            return orig(*args, **kwargs)

        return _fn

    base.forward = _wrap("base", orig_base_fwd)
    sampling.forward = _wrap("sampling", orig_samp_fwd)
    return base, sampling, calls


def _stub_model_for_noise_pred(*, base, sampling, calls):
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
    )

    model = ZImageDiffSynthModel.__new__(ZImageDiffSynthModel)
    model.device_torch = torch.device("cpu")
    model.torch_dtype = torch.float32
    model.train_torch_dtype = torch.float32
    model.model_config = SimpleNamespace(low_vram=False)
    model.gradient_checkpointing = False
    model._raw_dit = base
    model._main_is_diffusers = True
    model._sampling_is_diffusers = True
    model._sampling_transformer = SimpleNamespace(_inner_dit=sampling)
    model._sampling_network = None
    model.network = None
    model._place_training_dit = lambda device: calls.append(("place_main", str(device)))
    model._move_sampling_transformer = lambda device: calls.append(
        ("move_sampling", str(device))
    )
    model._park_sampling_dit_and_lora = lambda: (
        calls.append(("move_sampling", "cpu")) or True
    )
    model._move_main_network = lambda device: calls.append(("place_main", str(device)))
    model._force_network_to = lambda net, device: None
    model._flush_cuda = lambda: None
    return model


# --- Mode false: base DiT forward only (no Turbo train path) ---


def test_mode_false_get_noise_prediction_uses_base_dit():
    """Train forward uses the base DiT; never the sampling Turbo DiT."""
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
    )
    from toolkit.prompt_utils import PromptEmbeds

    base, sampling, calls = _mark_dit_pair()
    model = _stub_model_for_noise_pred(base=base, sampling=sampling, calls=calls)
    latents = torch.randn(1, 16, 4, 4)
    embeds = PromptEmbeds(torch.randn(1, 8, 16))
    pred = ZImageDiffSynthModel.get_noise_prediction(
        model,
        latents,
        torch.tensor([500.0]),
        embeds,
    )
    assert "base" in calls
    assert "sampling" not in calls
    assert any(
        isinstance(c, tuple) and c[0] == "move_sampling" and c[1] == "cpu"
        for c in calls
    )
    assert any(isinstance(c, tuple) and c[0] == "place_main" for c in calls)
    assert torch.allclose(pred, -torch.full_like(pred, 1.0))


# --- Unload sampling transformer after generate ---


def _stub_base_for_unload():
    from toolkit.models.base_model import BaseModel

    to_devices = []
    model = BaseModel.__new__(BaseModel)
    model.torch_dtype = torch.float32
    sampling = MagicMock()

    def _to(device, *args, **kwargs):
        to_devices.append(device)
        return sampling

    sampling.to = _to
    model._sampling_transformer = sampling
    return model, to_devices


def test_unload_sampling_transformer_after_generate(monkeypatch):
    prints = []
    monkeypatch.setattr(
        "toolkit.models.base_model.print_acc",
        lambda *a, **k: prints.append(a[0] if a else ""),
    )
    model, to_devices = _stub_base_for_unload()

    model._unload_sampling_transformer_after_generate()
    assert to_devices == ["cpu"]
    assert any("Unloaded sampling transformer to CPU" in p for p in prints)


# --- Sampling transformer .to residency (spy real move, not debug label alone) ---


@pytest.fixture
def _debug_enabled_restored():
    """Enable process-global debug; restore prior config after the test."""
    import toolkit.util.debug as debug_mod

    prev = debug_mod._debug_config
    debug_mod.set_debug_config(SimpleNamespace(debug=True))
    try:
        yield
    finally:
        debug_mod.set_debug_config(prev)


def _frozen_sampling_inner():
    """Frozen non-LoRA Linear so _first_frozen_base_param can detect need_move."""

    class _InnerDit(nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen_linear = nn.Linear(4, 4, bias=False)
            self.frozen_linear.weight.requires_grad_(False)
            self.lora_linear = nn.Linear(4, 4, bias=False)
            self.lora_linear.weight.requires_grad_(True)

    return _InnerDit()


def _spy_wrapper_to(wrapper):
    """Instance-bind spy on _DiTUnetWrapper.to; returns (to_calls list, restore)."""
    to_calls = []
    orig_to = wrapper.to

    def _spy(*args, **kwargs):
        to_calls.append(args[0] if args else kwargs.get("device"))
        return orig_to(*args, **kwargs)

    wrapper.to = _spy
    return to_calls, lambda: setattr(wrapper, "to", orig_to)


def _model_for_move_sampling(wrapper, statuses):
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
    )

    model = ZImageDiffSynthModel.__new__(ZImageDiffSynthModel)
    model.print_and_status_update = lambda msg: statuses.append(str(msg))
    model._sampling_transformer = wrapper
    model.device_torch = torch.device("cpu")
    return model


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for cpu→cuda sampling move",
)
def test_move_sampling_transformer_to_on_device_change_then_noop(_debug_enabled_restored):
    """(a) first different-device move calls .to + status; (b) same-device repeat skips both."""
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
        _DiTUnetWrapper,
    )

    inner = _frozen_sampling_inner()
    inner.frozen_linear.to("cpu")
    wrapper = _DiTUnetWrapper(inner)
    statuses = []
    model = _model_for_move_sampling(wrapper, statuses)
    to_calls, restore_to = _spy_wrapper_to(wrapper)

    try:
        statuses.clear()
        to_calls.clear()
        ZImageDiffSynthModel._move_sampling_transformer(model, "cuda")
        assert len(to_calls) == 1
        assert any("moving sampling transformer" in s for s in statuses)

        statuses.clear()
        to_calls.clear()
        ZImageDiffSynthModel._move_sampling_transformer(model, "cuda")
        assert to_calls == []
        assert not any("moving sampling transformer" in s for s in statuses)
    finally:
        restore_to()
        ZImageDiffSynthModel._move_sampling_transformer(model, "cpu")


def test_move_sampling_transformer_unfrozen_same_device_is_noop(_debug_enabled_restored):
    """Base weights still requiring grad are a device anchor, not a forced move."""
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
        _DiTUnetWrapper,
    )

    class _InnerDit(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = nn.Linear(4, 4, bias=False)
            self.lora_linear = nn.Linear(4, 4, bias=False)
            self.base.weight.requires_grad_(True)
            self.lora_linear.weight.requires_grad_(True)

    inner = _InnerDit()
    wrapper = _DiTUnetWrapper(inner)
    statuses = []
    model = _model_for_move_sampling(wrapper, statuses)
    to_calls, restore_to = _spy_wrapper_to(wrapper)

    try:
        moved = ZImageDiffSynthModel._move_sampling_transformer(model, "cpu")
        assert moved is False
        assert to_calls == []
    finally:
        restore_to()


def test_move_sampling_transformer_noop_no_debug_label(_debug_enabled_restored):
    """Post-fix: same-device no-op must not emit memory_debug [DEBUG Move ...] label."""
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
        _DiTUnetWrapper,
    )

    inner = _frozen_sampling_inner()
    wrapper = _DiTUnetWrapper(inner)
    statuses = []
    model = _model_for_move_sampling(wrapper, statuses)
    to_calls, restore_to = _spy_wrapper_to(wrapper)

    try:
        statuses.clear()
        to_calls.clear()
        ZImageDiffSynthModel._move_sampling_transformer(model, "cpu")
        assert to_calls == []
        assert not any("[DEBUG Move sampling transformer]" in s for s in statuses)
    finally:
        restore_to()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for cpu→cuda sampling move",
)
def test_move_sampling_transformer_flushes_only_on_cpu_to_cuda(_debug_enabled_restored):
    """Real CPU→CUDA flushes before st.to; no-op and CUDA→CPU do not."""
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
        _DiTUnetWrapper,
    )

    inner = _frozen_sampling_inner()
    inner.frozen_linear.to("cpu")
    wrapper = _DiTUnetWrapper(inner)
    statuses = []
    model = _model_for_move_sampling(wrapper, statuses)
    model.device_torch = torch.device("cuda")
    events = []
    model._flush_cuda = lambda: events.append("flush")
    to_calls, restore_to = _spy_wrapper_to(wrapper)
    orig_to = wrapper.to

    def _spy(*args, **kwargs):
        events.append("to")
        to_calls.append(args[0] if args else kwargs.get("device"))
        return orig_to(*args, **kwargs)

    wrapper.to = _spy
    try:
        events.clear()
        to_calls.clear()
        ZImageDiffSynthModel._move_sampling_transformer(model, "cuda")
        assert events == ["flush", "to"]

        events.clear()
        to_calls.clear()
        ZImageDiffSynthModel._move_sampling_transformer(model, "cuda")
        assert events == []

        events.clear()
        to_calls.clear()
        ZImageDiffSynthModel._move_sampling_transformer(model, "cpu")
        assert events == ["to"]
    finally:
        restore_to()
        if next(inner.parameters()).device.type == "cuda":
            orig_to("cpu")


def test_get_noise_prediction_repeats_do_not_call_sampling_to():
    """Pinned residency: three True + three False get_noise_prediction → sampling .to stays 0."""
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
        _DiTUnetWrapper,
    )
    from toolkit.prompt_utils import PromptEmbeds

    class _MarkDit(nn.Module):
        def __init__(self, name):
            super().__init__()
            self.name = name
            self.w = nn.Parameter(torch.ones(1), requires_grad=False)
            self.in_channels = 16

        def forward(self, latent_list, timestep, text_embeds, return_dict=False):
            b = len(latent_list)
            h, w = latent_list[0].shape[-2], latent_list[0].shape[-1]
            c = latent_list[0].shape[0]
            scale = 2.0 if self.name == "sampling" else 1.0
            outs = [torch.ones(c, 1, h, w) * scale for _ in range(b)]
            return (outs,)

    base = _MarkDit("base")
    sampling = _MarkDit("sampling")
    wrapper = _DiTUnetWrapper(sampling)

    model = ZImageDiffSynthModel.__new__(ZImageDiffSynthModel)
    model.device_torch = torch.device("cpu")
    model.torch_dtype = torch.float32
    model.train_torch_dtype = torch.float32
    model.model_config = SimpleNamespace(low_vram=False)
    model.gradient_checkpointing = False
    model._raw_dit = base
    model._main_is_diffusers = True
    model._sampling_is_diffusers = True
    model._sampling_transformer = wrapper
    model._sampling_network = None
    model.network = None
    model.print_and_status_update = lambda *a, **k: None
    model._flush_cuda = lambda: None
    model._force_network_to = lambda net, device: None

    base.to("cpu")
    _DiTUnetWrapper.to(wrapper, "cpu")

    to_calls, restore_to = _spy_wrapper_to(wrapper)
    latents = torch.randn(1, 16, 4, 4)
    embeds = PromptEmbeds(torch.randn(1, 8, 16))
    timesteps = torch.tensor([500.0])

    try:
        for _ in range(3):
            ZImageDiffSynthModel.get_noise_prediction(
                model, latents, timesteps, embeds
            )
        assert to_calls == []
    finally:
        restore_to()


def _mark_dit(name):
    """Tiny frozen DiT for get_noise_prediction residency/flush tests."""

    class _MarkDit(nn.Module):
        def __init__(self):
            super().__init__()
            self.name = name
            self.w = nn.Parameter(torch.ones(1), requires_grad=False)
            self.in_channels = 16

        def forward(self, latent_list, timestep, text_embeds, return_dict=False):
            b = len(latent_list)
            h, w = latent_list[0].shape[-2], latent_list[0].shape[-1]
            c = latent_list[0].shape[0]
            scale = 2.0 if self.name == "sampling" else 1.0
            outs = [torch.ones(c, 1, h, w) * scale for _ in range(b)]
            return (outs,)

    return _MarkDit()


def _model_for_flush_residency(base, wrapper):
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
    )

    model = ZImageDiffSynthModel.__new__(ZImageDiffSynthModel)
    model.device_torch = torch.device("cuda")
    model.torch_dtype = torch.float32
    model.train_torch_dtype = torch.float32
    model.model_config = SimpleNamespace(low_vram=False)
    model.gradient_checkpointing = False
    model._raw_dit = base
    model.model = None
    model._main_is_diffusers = True
    model._sampling_is_diffusers = True
    model._sampling_transformer = wrapper
    model._sampling_network = None
    model.network = None
    model.print_and_status_update = lambda *a, **k: None
    model._force_network_to = lambda net, device: None
    return model


def test_get_noise_prediction_repeat_does_not_flush_when_already_parked():
    """Pinned residency: inactive DiT already on CPU → park is no-op → no _flush_cuda."""
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
        _DiTUnetWrapper,
    )
    from toolkit.prompt_utils import PromptEmbeds

    base = _mark_dit("base")
    sampling = _mark_dit("sampling")
    wrapper = _DiTUnetWrapper(sampling)
    model = _model_for_flush_residency(base, wrapper)

    flush_count = {"n": 0}
    orig_flush = model._flush_cuda

    def _spy_flush():
        flush_count["n"] += 1
        # no-op body is enough for counting; keep call site reachable

    model._flush_cuda = _spy_flush

    latents = torch.randn(1, 16, 4, 4)
    embeds = PromptEmbeds(torch.randn(1, 8, 16))
    timesteps = torch.tensor([500.0])

    try:
        wrapper.to("cpu")
        base.to("cuda")
        flush_count["n"] = 0
        for _ in range(2):
            ZImageDiffSynthModel.get_noise_prediction(
                model, latents, timesteps, embeds
            )
        assert flush_count["n"] == 0
    finally:
        model._flush_cuda = orig_flush
        try:
            base.to("cpu")
            wrapper.to("cpu")
        except Exception:
            pass

@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for flush gating residency tests",
)
def test_get_noise_prediction_first_park_off_cuda_flushes_then_noop():
    """First park that moves inactive DiT off CUDA flushes; repeat does not."""
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
        _DiTUnetWrapper,
    )
    from toolkit.prompt_utils import PromptEmbeds

    base = _mark_dit("base")
    sampling = _mark_dit("sampling")
    wrapper = _DiTUnetWrapper(sampling)
    model = _model_for_flush_residency(base, wrapper)

    flush_count = {"n": 0}

    def _spy_flush():
        flush_count["n"] += 1

    model._flush_cuda = _spy_flush

    latents = torch.randn(1, 16, 4, 4)
    embeds = PromptEmbeds(torch.randn(1, 8, 16))
    timesteps = torch.tensor([500.0])

    try:
        base.to("cuda")
        wrapper.to("cuda")

        ZImageDiffSynthModel.get_noise_prediction(model, latents, timesteps, embeds)
        assert flush_count["n"] >= 1
        after_first = flush_count["n"]

        ZImageDiffSynthModel.get_noise_prediction(model, latents, timesteps, embeds)
        assert flush_count["n"] == after_first
    finally:
        try:
            base.to("cpu")
            wrapper.to("cpu")
        except Exception:
            pass

def test_set_device_state_batch_generate_keeps_unet_cpu(monkeypatch):
    """generate preset must not remount main DiT while sampling generate is active."""
    from toolkit.models.base_model import BaseModel
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
    )

    captured = {}

    def _fake_set(self, state):
        captured["unet_device"] = state["unet"]["device"]

    monkeypatch.setattr(BaseModel, "set_device_state", _fake_set)
    model = object.__new__(ZImageDiffSynthModel)
    model._sampling_in_batch_generate = True
    model._text_cache_residency_active = False
    ZImageDiffSynthModel.set_device_state(
        model,
        {
            "unet": {
                "device": torch.device("cuda"),
                "training": False,
                "requires_grad": False,
            },
            "vae": {"device": "cpu", "training": False, "requires_grad": False},
            "text_encoder": {
                "device": "cpu",
                "training": False,
                "requires_grad": False,
            },
        },
    )
    assert torch.device(captured["unet_device"]).type == "cpu"


def test_get_generation_pipeline_does_not_from_pretrained(monkeypatch):
    """Sample() must reuse in-memory TE/DiT; not reload Turbo via from_pretrained."""
    from extensions_built_in.diffusion_models.z_image_diffsynth import sampling as sampling_mod
    from toolkit.unloader import FakeTextEncoder

    captured = {}

    class _FakePipe:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise AssertionError(
                "ZImagePipeline.from_pretrained must not reload TE/DiT on sample"
            )

    monkeypatch.setattr(sampling_mod, "ZImagePipeline", _FakePipe, raising=False)
    import diffusers

    monkeypatch.setattr(diffusers, "ZImagePipeline", _FakePipe)

    te = FakeTextEncoder(device=torch.device("cpu"), dtype=torch.float32)
    inner = nn.Linear(2, 2)
    wrapper = SimpleNamespace(_inner_dit=inner)
    vae = nn.Identity()
    vae.vae_decoder = vae
    sd = SimpleNamespace(
        _sampling_is_diffusers=True,
        _main_is_diffusers=True,
        _sampling_transformer=wrapper,
        model=wrapper,
        model_config=SimpleNamespace(
            model_kwargs={"loader": "diffusers"},
            sampling_name_or_path="/would-reload-turbo",
        ),
        vae=vae,
        text_encoder=[te],
        tokenizer=["tok"],
        device_torch=torch.device("cpu"),
        torch_dtype=torch.float32,
    )
    pipe = sampling_mod.get_generation_pipeline(sd)
    assert pipe is not None
    assert captured["transformer"] is inner
    assert captured["text_encoder"] is te


def _frozen_linear() -> nn.Linear:
    module = nn.Linear(4, 4, bias=False)
    for param in module.parameters():
        param.requires_grad_(False)
    return module


def _on_cuda(module: nn.Module) -> bool:
    return next(module.parameters()).device.type == "cuda"


def test_restore_false_parks_sampling_before_base_h2d():
    """Normal restore hosts the base only after sampling is on CPU."""
    from toolkit.unloader import _restore_normal_train_layout

    if not torch.cuda.is_available():
        order = []
        sampling_on_cuda = {"v": True}
        sampling = _frozen_linear()
        network = nn.Linear(2, 2)

        def move_sampling(dev):
            order.append(("sampling", torch.device(dev).type))
            if torch.device(dev).type == "cpu":
                sampling_on_cuda["v"] = False
            return True

        def move_main(dev):
            assert not sampling_on_cuda["v"]
            order.append(("main", torch.device(dev).type))

        model = SimpleNamespace(
            unet=_frozen_linear(),
            network=network,
            _sampling_transformer=sampling,
            _move_sampling_transformer=move_sampling,
            _move_main_network=move_main,
            _flush_cuda=lambda: order.append("flush"),
        )
        _restore_normal_train_layout(model, "cuda")
        assert order == [("sampling", "cpu"), "flush", ("main", "cuda")]
        return

    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
    )

    base = _frozen_linear()
    sampling = _frozen_linear().to("cuda")
    model = ZImageDiffSynthModel.__new__(ZImageDiffSynthModel)
    model.device_torch = torch.device("cuda")
    model.torch_dtype = torch.float32
    model._raw_dit = base
    model.model = base
    model.network = None
    model._sampling_transformer = sampling
    model._sampling_network = None
    model.print_and_status_update = lambda *a, **k: None
    order = []
    real_main = ZImageDiffSynthModel._move_main_network
    real_flush = ZImageDiffSynthModel._flush_cuda

    def wrapped_flush():
        assert not _on_cuda(sampling)
        assert not _on_cuda(base)
        order.append("flush")
        return real_flush(model)

    def wrapped_main(device):
        assert order == ["flush"]
        assert not _on_cuda(sampling)
        order.append("main")
        return real_main(model, device)

    model._flush_cuda = wrapped_flush
    model._move_main_network = wrapped_main
    _restore_normal_train_layout(model, "cuda")
    assert order == ["flush", "main"]
    assert _on_cuda(base)
    assert not _on_cuda(sampling)


def test_restore_noop_park_skips_flush():
    """Sampling already on CPU: normal restore must not flush before the base move."""
    from toolkit.unloader import _restore_normal_train_layout

    order = []
    model = SimpleNamespace(
        unet=_frozen_linear(),
        network=nn.Linear(2, 2),
        _sampling_transformer=_frozen_linear(),
        _move_sampling_transformer=lambda dev: order.append("sampling") or False,
        _move_main_network=lambda dev: order.append("main"),
        _flush_cuda=lambda: order.append("flush"),
    )
    _restore_normal_train_layout(model, "cuda")
    assert order == ["sampling", "main"]


def test_set_device_state_false_parks_sampling_before_unet_cuda(monkeypatch):
    """False preset must park sampling before unet lands on CUDA."""
    from toolkit.models.base_model import BaseModel
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
    )

    if not torch.cuda.is_available():
        order = []
        sampling_on_cuda = {"v": True}

        def fake_super(self, state):
            assert not sampling_on_cuda["v"]
            order.append("unet_to")

        monkeypatch.setattr(BaseModel, "set_device_state", fake_super)
        model = object.__new__(ZImageDiffSynthModel)
        model._sampling_in_batch_generate = False
        model._text_cache_residency_active = False

        def park():
            order.append("park")
            sampling_on_cuda["v"] = False
            return True

        model._park_sampling_dit_and_lora = park
        model._flush_cuda = lambda: order.append("flush")
        ZImageDiffSynthModel.set_device_state(
            model,
            {"unet": {"device": "cuda", "training": False, "requires_grad": False}},
        )
        assert order == ["park", "flush", "unet_to"]
        return

    base = _frozen_linear()
    sampling = _frozen_linear().to("cuda")
    vae = nn.Linear(2, 2)
    text_encoder = nn.Linear(2, 2)
    model = ZImageDiffSynthModel.__new__(ZImageDiffSynthModel)
    model.device_torch = torch.device("cuda")
    model.torch_dtype = torch.float32
    model._raw_dit = base
    model.model = base
    model._sampling_transformer = sampling
    model._sampling_network = None
    model.network = None
    model.vae = vae
    model.text_encoder = text_encoder
    model.adapter = None
    model.refiner_unet = None
    model._sampling_in_batch_generate = False
    model._text_cache_residency_active = False
    model.print_and_status_update = lambda *a, **k: None
    orig_to = base.to
    saw_base_h2d = {"v": False}

    def wrapped_to(*args, **kwargs):
        target = args[0] if args else kwargs.get("device")
        if target is not None and torch.device(target).type == "cuda":
            assert not _on_cuda(sampling)
            saw_base_h2d["v"] = True
        return orig_to(*args, **kwargs)

    base.to = wrapped_to
    ZImageDiffSynthModel.set_device_state(
        model,
        {
            "vae": {"training": False, "device": "cpu"},
            "unet": {"training": False, "requires_grad": False, "device": "cuda"},
            "text_encoder": {
                "training": False,
                "requires_grad": False,
                "device": "cpu",
            },
        },
    )
    assert saw_base_h2d["v"]
    assert _on_cuda(base)
    assert not _on_cuda(sampling)


def test_generate_run_parks_base_before_sampling_h2d():
    """Sample host-to-device of sampling waits until the base DiT is on CPU."""
    from toolkit.config_modules import GenerateImageConfig
    from toolkit.prompt_utils import PromptEmbeds
    from extensions_built_in.diffusion_models.z_image_diffsynth.model import (
        ZImageDiffSynthModel,
    )

    class _Pipe:
        image_processor = None

        def __call__(self, **kwargs):
            return SimpleNamespace(images=torch.zeros(1, 4, 2, 2))

        def decode_latents_to_pil(self, latents):
            return ["ok"]

    if not torch.cuda.is_available():
        order = []
        base_on_cuda = {"v": True}
        model = ZImageDiffSynthModel.__new__(ZImageDiffSynthModel)
        model.device_torch = torch.device("cuda")
        model._sampling_transformer = object()
        model._sampling_in_batch_generate = False
        model._restore_train_residency = lambda: order.append("restore")

        def park():
            order.append("park_base")
            base_on_cuda["v"] = False
            return True

        def move_sampling(device):
            if torch.device(device).type == "cuda":
                assert not base_on_cuda["v"]
                order.append("sampling_h2d")
            else:
                order.append("sampling_cpu")
            return torch.device(device).type == "cpu"

        model._park_base_dit_and_lora = park
        model._flush_cuda = lambda: order.append("flush")
        model._move_sampling_transformer = move_sampling
        ZImageDiffSynthModel.generate_single_image(
            model,
            _Pipe(),
            GenerateImageConfig(
                prompt="x",
                width=64,
                height=64,
                num_inference_steps=1,
                output_path="unused.png",
            ),
            PromptEmbeds(torch.zeros(2, 4)),
            PromptEmbeds(torch.zeros(2, 4)),
            torch.Generator(),
            {},
        )
        assert order[:4] == ["park_base", "flush", "sampling_h2d", "sampling_cpu"]
        return

    base = _frozen_linear().to("cuda")
    sampling = _frozen_linear()
    model = ZImageDiffSynthModel.__new__(ZImageDiffSynthModel)
    model.device_torch = torch.device("cuda")
    model.torch_dtype = torch.float32
    model._raw_dit = base
    model.model = base
    model.network = None
    model._sampling_network = None
    model._sampling_transformer = sampling
    model._sampling_in_batch_generate = False
    model.gradient_checkpointing = False
    model.print_and_status_update = lambda *a, **k: None
    model._restore_train_residency = lambda: None
    h2d_base = []
    real_move = ZImageDiffSynthModel._move_sampling_transformer

    def wrapped_move(device):
        target = torch.device(device)
        if target.type == "cuda":
            assert not _on_cuda(base)
            h2d_base.append(next(base.parameters()).device.type)
        result = real_move(model, device)
        assert not (_on_cuda(base) and _on_cuda(sampling))
        return result

    model._move_sampling_transformer = wrapped_move
    ZImageDiffSynthModel.generate_single_image(
        model,
        _Pipe(),
        GenerateImageConfig(
            prompt="x",
            width=64,
            height=64,
            num_inference_steps=1,
            output_path="unused.png",
        ),
        PromptEmbeds(torch.zeros(2, 4)),
        PromptEmbeds(torch.zeros(2, 4)),
        torch.Generator(),
        {},
    )
    assert h2d_base == ["cpu"]
    assert not _on_cuda(base)
    assert not _on_cuda(sampling)


