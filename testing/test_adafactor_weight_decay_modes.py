"""Tests for Adafactor weight_decay_mode behavior."""

import pytest
import torch

from toolkit.optimizers.adafactor import Adafactor


def _make_opt(
    weight_decay_mode: str,
    lr: float = 0.2,
    wd: float = 0.1,
    wd_increment: float = 0.0,
):
    param = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
    opt = Adafactor(
        [param],
        lr=lr,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
        beta1=None,
        weight_decay=wd,
        weight_decay_increment=wd_increment,
        weight_decay_mode=weight_decay_mode,
    )
    return opt, param


def test_weight_decay_mode_update_rms_uses_update_scale():
    opt, param = _make_opt("update_rms")
    before = param.detach().clone()
    param.grad = torch.zeros_like(param)
    opt.step()
    assert torch.allclose(param, before)


def test_weight_decay_mode_param_rms_uses_parameter_rms():
    opt, param = _make_opt("param_rms", lr=0.2, wd=0.1)
    before = param.detach().clone()
    param.grad = torch.zeros_like(param)
    opt.step()
    expected = before * (1.0 - 0.1 * 1.0)
    assert torch.allclose(param, expected)


def test_weight_decay_mode_absolute_uses_lr():
    opt, param = _make_opt("absolute", lr=0.2, wd=0.1)
    before = param.detach().clone()
    param.grad = torch.zeros_like(param)
    opt.step()
    expected = before * (1.0 - 0.1 * 0.2)
    assert torch.allclose(param, expected)


def test_weight_decay_mode_constant_uses_raw_wd():
    opt, param = _make_opt("constant", lr=0.2, wd=0.1)
    before = param.detach().clone()
    param.grad = torch.zeros_like(param)
    opt.step()
    expected = before * (1.0 - 0.1)
    assert torch.allclose(param, expected)


def test_effective_wd_mode_update_rms_uses_update_scale():
    opt, param = _make_opt("update_rms", lr=0.2, wd=0.1)
    param.grad = torch.zeros_like(param)
    opt.step()
    assert opt.get_mean_effective_wd() == pytest.approx(0.0)


def test_effective_wd_mode_param_rms_uses_parameter_scale():
    opt, param = _make_opt("param_rms", lr=0.2, wd=0.1)
    param.grad = torch.zeros_like(param)
    opt.step()
    assert opt.get_mean_effective_wd() == pytest.approx(0.1)


def test_effective_wd_mode_absolute_uses_lr_scale():
    opt, param = _make_opt("absolute", lr=0.2, wd=0.1)
    param.grad = torch.zeros_like(param)
    opt.step()
    assert opt.get_mean_effective_wd() == pytest.approx(0.1 * 0.2)


def test_effective_wd_mode_constant_ignores_lr():
    opt, param = _make_opt("constant", lr=0.2, wd=0.1)
    param.grad = torch.zeros_like(param)
    opt.step()
    assert opt.get_mean_effective_wd() == pytest.approx(0.1)


def test_effective_wd_zero_when_weight_decay_zero():
    opt, param = _make_opt("absolute", lr=0.2, wd=0.0)
    param.grad = torch.zeros_like(param)
    opt.step()
    assert opt.get_mean_effective_wd() == pytest.approx(0.0)


def test_set_weight_decay_mode_updates_groups():
    opt, _ = _make_opt("absolute")
    opt.set_weight_decay_mode("param_rms")
    assert opt._weight_decay_mode == "param_rms"
    assert all(g["weight_decay_mode"] == "param_rms" for g in opt.param_groups)
    opt.set_weight_decay_mode("constant")
    assert opt._weight_decay_mode == "constant"
    assert all(g["weight_decay_mode"] == "constant" for g in opt.param_groups)


def test_weight_decay_increment_applies_after_step():
    opt, param = _make_opt("absolute", lr=0.2, wd=0.1, wd_increment=0.05)
    before_step_1 = param.detach().clone()
    param.grad = torch.zeros_like(param)
    opt.step()

    expected_step_1 = before_step_1 * (1.0 - 0.1 * 0.2)
    assert torch.allclose(param, expected_step_1)
    assert opt.get_mean_effective_wd() == pytest.approx(0.1 * 0.2)
    assert opt.get_weight_decay() == pytest.approx(0.15)

    before_step_2 = param.detach().clone()
    param.grad = torch.zeros_like(param)
    opt.step()

    expected_step_2 = before_step_2 * (1.0 - 0.15 * 0.2)
    assert torch.allclose(param, expected_step_2)
    assert opt.get_mean_effective_wd() == pytest.approx(0.15 * 0.2)
    assert opt.get_weight_decay() == pytest.approx(0.2)


def test_weight_decay_increment_negative_clamps_to_zero():
    opt, param = _make_opt("absolute", lr=0.2, wd=0.05, wd_increment=-0.1)
    param.grad = torch.zeros_like(param)
    opt.step()
    assert opt.get_weight_decay() == pytest.approx(0.0)


def test_weight_decay_increment_positive_clamps_to_one():
    opt, param = _make_opt("absolute", lr=0.2, wd=0.95, wd_increment=0.1)
    param.grad = torch.zeros_like(param)
    opt.step()
    assert opt.get_weight_decay() == pytest.approx(1.0)


def test_base_weight_decay_unchanged_while_param_groups_accumulate():
    """_weight_decay stays at base; param_groups weight_decay grows with increment."""
    opt, param = _make_opt("absolute", lr=0.2, wd=0.1, wd_increment=0.05)
    param.grad = torch.zeros_like(param)
    opt.step()
    assert opt._weight_decay == pytest.approx(0.1)
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.15)
    assert opt.param_groups[0]["weight_decay"] != opt._weight_decay

    param.grad = torch.zeros_like(param)
    opt.step()
    assert opt._weight_decay == pytest.approx(0.1)
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.2)
    assert opt.get_weight_decay() == pytest.approx(0.2)


def test_set_weight_decay_increment_updates_groups():
    opt, _ = _make_opt("absolute")
    opt.set_weight_decay_increment(0.01)
    assert opt._weight_decay_increment == 0.01
    assert all(g["weight_decay_increment"] == 0.01 for g in opt.param_groups)


def test_get_weight_decay_returns_current_value():
    opt, _ = _make_opt("absolute", wd=0.123)
    assert opt.get_weight_decay() == pytest.approx(0.123)


def test_load_state_dict_uses_constructor_weight_decay_when_increment_is_zero():
    opt, param = _make_opt("absolute", lr=0.2, wd=0.1, wd_increment=0.05)
    param.grad = torch.zeros_like(param)
    opt.step()
    param.grad = torch.zeros_like(param)
    opt.step()
    assert opt.get_weight_decay() == pytest.approx(0.2)

    state = opt.state_dict()
    opt2, _ = _make_opt("absolute", lr=0.2, wd=0.07, wd_increment=0.0)
    opt2.load_state_dict(state)
    assert opt2.get_weight_decay() == pytest.approx(0.07)
    assert opt2.param_groups[0]["weight_decay_increment"] == pytest.approx(0.0)


def test_load_state_dict_uses_constructor_weight_decay_when_increment_is_none():
    param = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
    opt = Adafactor(
        [param],
        lr=0.2,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
        beta1=None,
        weight_decay=0.2,
        weight_decay_increment=0.05,
        weight_decay_mode="absolute",
    )
    state = opt.state_dict()

    param2 = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
    opt2 = Adafactor(
        [param2],
        lr=0.2,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
        beta1=None,
        weight_decay=0.04,
        weight_decay_increment=None,
        weight_decay_mode="absolute",
    )
    opt2.load_state_dict(state)
    assert opt2.get_weight_decay() == pytest.approx(0.04)

    param2.grad = torch.zeros_like(param2)
    opt2.step()
    assert opt2.get_weight_decay() == pytest.approx(0.04)


def test_load_state_dict_preserves_accumulated_weight_decay_from_checkpoint():
    opt, param = _make_opt("absolute", lr=0.2, wd=0.1, wd_increment=0.05)
    param.grad = torch.zeros_like(param)
    opt.step()
    param.grad = torch.zeros_like(param)
    opt.step()
    assert opt.get_weight_decay() == pytest.approx(0.2)

    state = opt.state_dict()
    opt2, _ = _make_opt("absolute", lr=0.2, wd=0.1, wd_increment=0.05)
    opt2.load_state_dict(state)
    assert opt2.get_weight_decay() == pytest.approx(0.2)
    assert opt2._weight_decay == pytest.approx(0.1)

    # Accumulation resumes from checkpointed value.
    opt2.param_groups[0]["params"][0].grad = torch.zeros_like(opt2.param_groups[0]["params"][0])
    opt2.step()
    assert opt2.get_weight_decay() == pytest.approx(0.25)


def test_invalid_weight_decay_mode_raises():
    with pytest.raises(ValueError):
        _make_opt("unknown_mode")
