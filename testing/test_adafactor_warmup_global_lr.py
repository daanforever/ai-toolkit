"""Unit tests for Adafactor group-level warmup (_global_lr / _warmup_update_group)."""

import math

import pytest
import torch

from toolkit.optimizers.adafactor import Adafactor


def test_warmup_single_increment_per_step_two_params():
    """One optimizer.step must advance group warmup once, not once per parameter."""
    w1 = torch.nn.Parameter(torch.ones(4))
    w2 = torch.nn.Parameter(torch.ones(4))
    opt = Adafactor(
        [w1, w2],
        lr=1.0,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=10,
        beta1=None,
        weight_decay=0.0,
    )
    w1.grad = torch.zeros_like(w1)
    w2.grad = torch.zeros_like(w2)
    g = opt.param_groups[0]
    eps1 = g["eps"][1]
    opt.step()
    assert g["warmup_progress"] == 1
    assert g["warmup_lr"] == pytest.approx(1.0 * eps1)


def test_warmup_advances_when_no_grad():
    """Warmup ticks once per step() even if no parameter receives an update."""
    w1 = torch.nn.Parameter(torch.ones(2))
    opt = Adafactor(
        [w1],
        lr=0.5,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=5,
        beta1=None,
        weight_decay=0.0,
    )
    g = opt.param_groups[0]
    eps1 = g["eps"][1]
    w1.grad = None
    opt.step()
    assert g["warmup_progress"] == 1
    assert g["warmup_lr"] == pytest.approx(0.5 * eps1)


def test_warmup_no_spurious_segment_after_complete():
    """After warmup finishes, idle steps must not restart a segment (warmup_target vs lr)."""
    w1 = torch.nn.Parameter(torch.ones(1))
    opt = Adafactor(
        [w1],
        lr=1.0,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=2,
        beta1=None,
        weight_decay=0.0,
    )
    w1.grad = torch.zeros_like(w1)
    g = opt.param_groups[0]
    opt.step()
    opt.step()
    assert not g.get("warmup_active", True)
    assert g["warmup_target"] == 1.0
    opt.step()
    assert not g.get("warmup_active", True)
    assert "warmup_progress" not in g


def test_warmup_final_intermediate_lr_is_applied_before_cleanup():
    """For warmup_steps=2, step2 must still use intermediate warmup_lr, not jump to target."""
    w1 = torch.nn.Parameter(torch.ones(1))
    opt = Adafactor(
        [w1],
        lr=1.0,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=2,
        beta1=None,
        weight_decay=0.0,
        factored=False,
    )
    g = opt.param_groups[0]
    eps1 = g["eps"][1]
    expected_step_1_lr = 1.0 * eps1
    expected_step_2_lr = expected_step_1_lr + (1.0 - expected_step_1_lr) / 2.0

    w1.grad = torch.zeros_like(w1)
    opt.step()
    assert g["lr_mean"].item() == pytest.approx(expected_step_1_lr)

    w1.grad = torch.zeros_like(w1)
    opt.step()
    assert g["lr_mean"].item() == pytest.approx(expected_step_2_lr)

    # Cleanup happens on the next step, then base lr is used.
    w1.grad = torch.zeros_like(w1)
    opt.step()
    assert g["lr_mean"].item() == pytest.approx(1.0)


def test_warmup_groups_complete_independently():
    """When one group completes its segment, other groups keep warming up."""
    p1 = torch.nn.Parameter(torch.ones(2))
    p2 = torch.nn.Parameter(torch.ones(2))
    opt = Adafactor(
        [{"params": [p1]}, {"params": [p2]}],
        lr=1.0,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=10,
        beta1=None,
        weight_decay=0.0,
    )
    g0, g1 = opt.param_groups
    g0["warmup_steps"] = 2
    g1["warmup_steps"] = 10

    for _ in range(2):
        p1.grad = torch.zeros_like(p1)
        p2.grad = torch.zeros_like(p2)
        opt.step()

    # First group completed its segment; delayed cleanup still pending.
    assert g0.get("warmup_complete_pending_cleanup") is True
    assert "warmup_lr" in g0

    # Second group must still be warming independently.
    assert g1.get("warmup_active") is True
    assert "warmup_lr" in g1
    assert g1["warmup_progress"] == 2


def test_warmup_boost_up_overshoots_then_snaps_to_target():
    """Upward segment ramps toward lr * boost; cleanup snaps to real lr."""
    w1 = torch.nn.Parameter(torch.ones(1))
    lr = 1e-4
    boost = 2.0
    steps = 4
    opt = Adafactor(
        [w1],
        lr=lr,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=steps,
        warmup_boost=boost,
        beta1=None,
        weight_decay=0.0,
        factored=False,
    )
    g = opt.param_groups[0]
    eps1 = g["eps"][1]
    lr_start = lr * eps1
    lr_interp = lr * boost
    expected_delta = (lr_interp - lr_start) / steps

    w1.grad = torch.zeros_like(w1)
    opt.step()
    assert g["warmup_target"] == lr
    assert g["warmup_delta"] == pytest.approx(expected_delta)
    assert g["warmup_lr"] == pytest.approx(lr_start)

    for _ in range(steps - 1):
        w1.grad = torch.zeros_like(w1)
        opt.step()

    assert g.get("warmup_complete_pending_cleanup") is True
    last_warmup_lr = lr_start + (steps - 1) * expected_delta
    assert g["warmup_lr"] == pytest.approx(last_warmup_lr)
    assert last_warmup_lr > lr

    w1.grad = torch.zeros_like(w1)
    opt.step()
    assert "warmup_lr" not in g
    assert g["lr_mean"].item() == pytest.approx(lr)
    assert g["warmup_lr_previous"] == pytest.approx(lr)


def test_warmup_boost_down_undershoots_then_snaps_to_target():
    """Downward segment ramps toward lr / boost; cleanup snaps to real lr."""
    w1 = torch.nn.Parameter(torch.ones(1))
    lr_high = 1e-4
    lr_low = 1e-5
    boost = 2.0
    # Need enough steps so last intermediate (p=N-1) crosses below real lr_low.
    steps = 20
    opt = Adafactor(
        [w1],
        lr=lr_high,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=steps,
        warmup_boost=boost,
        beta1=None,
        weight_decay=0.0,
        factored=False,
    )
    g = opt.param_groups[0]

    # Complete initial upward segment and cleanup so previous == lr_high.
    for _ in range(steps + 1):
        w1.grad = torch.zeros_like(w1)
        opt.step()
    assert g["warmup_lr_previous"] == pytest.approx(lr_high)

    g["lr"] = lr_low
    lr_interp = lr_low / boost
    expected_delta = (lr_interp - lr_high) / steps

    w1.grad = torch.zeros_like(w1)
    opt.step()
    assert g["warmup_target"] == lr_low
    assert g["warmup_delta"] == pytest.approx(expected_delta)
    assert g["warmup_lr"] == pytest.approx(lr_high)

    for _ in range(steps - 1):
        w1.grad = torch.zeros_like(w1)
        opt.step()

    assert g.get("warmup_complete_pending_cleanup") is True
    last_warmup_lr = lr_high + (steps - 1) * expected_delta
    assert g["warmup_lr"] == pytest.approx(last_warmup_lr)
    assert last_warmup_lr < lr_low

    w1.grad = torch.zeros_like(w1)
    opt.step()
    assert "warmup_lr" not in g
    assert g["lr_mean"].item() == pytest.approx(lr_low)
    assert g["warmup_lr_previous"] == pytest.approx(lr_low)


def test_warmup_boost_independent_groups_keep_previous_on_own_cleanup():
    """Each group snaps warmup_lr_previous to its real lr only when it completes."""
    p1 = torch.nn.Parameter(torch.ones(2))
    p2 = torch.nn.Parameter(torch.ones(2))
    lr = 1.0
    boost = 2.0
    opt = Adafactor(
        [{"params": [p1]}, {"params": [p2]}],
        lr=lr,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=10,
        warmup_boost=boost,
        beta1=None,
        weight_decay=0.0,
    )
    g0, g1 = opt.param_groups
    g0["warmup_steps"] = 2
    g1["warmup_steps"] = 10

    for _ in range(2):
        p1.grad = torch.zeros_like(p1)
        p2.grad = torch.zeros_like(p2)
        opt.step()

    assert g0.get("warmup_complete_pending_cleanup") is True
    assert g1.get("warmup_active") is True
    assert "warmup_lr" in g1
    # Still mid-ramp toward lr * boost; previous tracks intermediate warmup_lr.
    assert g1["warmup_lr_previous"] == pytest.approx(g1["warmup_lr"])
    assert g1["warmup_lr"] > lr * g1["eps"][1]

    p1.grad = torch.zeros_like(p1)
    p2.grad = torch.zeros_like(p2)
    opt.step()
    assert "warmup_lr" not in g0
    assert g0["warmup_lr_previous"] == pytest.approx(lr)
    assert g1.get("warmup_active") is True


def test_warmup_scale_lr_keeps_effective_lr_on_gaussian_ramp():
    """Index scaling changes the height of the ramp, not its step count.

    Tail groups used to take the unscaled delta in effective space, finish early,
    and then explode on the next segment when that LR was divided by the new weight.
    """
    p_hi = torch.nn.Parameter(torch.ones(2))
    p_lo = torch.nn.Parameter(torch.ones(2))
    p_max = torch.nn.Parameter(torch.ones(2))
    lr = 1.0
    steps = 10
    opt = Adafactor(
        [
            {"params": [p_hi], "index": 0},
            {"params": [p_lo], "index": 1},
            {"params": [p_max], "index": 2},
        ],
        lr=lr,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=steps,
        beta1=None,
        weight_decay=0.0,
        factored=False,
        scale_lr_by_index=True,
        scale_lr_mean=0.0,
        scale_lr_std=0.5,
    )
    g_hi, g_lo, g_max = opt.param_groups
    eps0 = float(g_hi["eps"][0])
    eps1 = float(g_hi["eps"][1])
    w_hi = opt._index_lr_multiplier(g_hi)
    w_lo = opt._index_lr_multiplier(g_lo)
    w_max = opt._index_lr_multiplier(g_max)
    assert w_hi > w_lo > w_max
    assert w_hi == pytest.approx(1.0)

    target_lo = opt._to_effective_lr(lr, g_lo)
    assert target_lo == pytest.approx(lr * w_lo + eps0)

    for step_i in range(steps - 1):
        for p in (p_hi, p_lo, p_max):
            p.grad = torch.zeros_like(p)
        opt.step()
        assert g_hi.get("warmup_active") is True
        assert g_lo.get("warmup_active") is True
        assert g_max.get("warmup_active") is True
        progress = step_i
        for group, weight in ((g_hi, w_hi), (g_lo, w_lo), (g_max, w_max)):
            scheduled = lr * eps1 + progress * ((lr - lr * eps1) / steps)
            assert group["warmup_lr"] == pytest.approx(scheduled * weight + eps0)
            assert abs(group["warmup_lr"]) < 2.0

    for p in (p_hi, p_lo, p_max):
        p.grad = torch.zeros_like(p)
    opt.step()
    assert g_hi.get("warmup_complete_pending_cleanup") is True
    assert g_lo.get("warmup_complete_pending_cleanup") is True
    assert g_max.get("warmup_complete_pending_cleanup") is True


def _warmup_key_snapshot(group):
    return {
        key: group[key]
        for key in group
        if key.startswith("warmup_")
    }


def test_same_scale_lr_config_does_not_touch_warmup():
    """Repeating the active scale config leaves warmup keys and LR unchanged."""
    p0 = torch.nn.Parameter(torch.ones(2))
    p1 = torch.nn.Parameter(torch.ones(2))
    opt = Adafactor(
        [
            {"params": [p0], "index": 0, "name": "layers_0"},
            {"params": [p1], "index": 1, "name": "layers_1"},
        ],
        lr=1e-4,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=10,
        beta1=None,
        weight_decay=0.0,
        factored=False,
        scale_lr_by_index=True,
        scale_lr_mean=0.0,
        scale_lr_std=0.5,
        scale_lr_mask=["layers"],
    )
    p0.grad = torch.zeros_like(p0)
    p1.grad = torch.zeros_like(p1)
    opt.step()
    before_keys = [_warmup_key_snapshot(g) for g in opt.param_groups]
    before_lrs = opt.get_learning_rates()

    opt.set_scale_lr_config(mean=0.0, std=0.5, mask=["layers"])
    opt.set_scale_lr_by_index(True)

    assert [_warmup_key_snapshot(g) for g in opt.param_groups] == before_keys
    assert opt.get_learning_rates() == before_lrs


def test_warmup_after_runtime_scale_lr_config_change():
    """A real scale change continues from the current warmup level."""
    p0 = torch.nn.Parameter(torch.ones(2))
    p1 = torch.nn.Parameter(torch.ones(2))
    lr = 1.0
    steps = 10
    opt = Adafactor(
        [
            {"params": [p0], "index": 0, "name": "layers_0"},
            {"params": [p1], "index": 1, "name": "layers_1"},
        ],
        lr=lr,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=steps,
        beta1=None,
        weight_decay=0.0,
        factored=False,
        scale_lr_by_index=True,
        scale_lr_mean=0.0,
        scale_lr_std=0.5,
    )
    g0, g1 = opt.param_groups

    p0.grad = torch.zeros_like(p0)
    p1.grad = torch.zeros_like(p1)
    opt.step()
    assert g0.get("warmup_lr_effective") is True
    prev = g0["warmup_lr_previous"]

    opt.set_scale_lr_config(mean=1.0, std=0.25, mask=["layers"])
    assert g0["warmup_lr_previous"] == prev
    assert "warmup_lr" in g0
    assert opt.scale_lr_mean == pytest.approx(1.0)
    assert opt.scale_lr_std == pytest.approx(0.25)

    p0.grad = torch.zeros_like(p0)
    p1.grad = torch.zeros_like(p1)
    opt.step()
    assert g0["warmup_start"] == pytest.approx(prev)
    assert g0["warmup_lr"] == pytest.approx(prev)
    eps1 = float(g0["eps"][1])
    fresh = opt._to_effective_lr(lr * eps1, g0)
    assert g0["warmup_lr"] != pytest.approx(fresh)
    assert g1.get("warmup_lr_effective") is True


def test_warmup_mask_unmatched_to_matched_continues_from_current_level():
    """Mask change unmatched->matched starts the new segment at the current LR."""
    p0 = torch.nn.Parameter(torch.ones(2))
    p1 = torch.nn.Parameter(torch.ones(2))
    lr = 1.0
    steps = 10
    opt = Adafactor(
        [
            {"params": [p0], "index": 0, "name": "layers_0"},
            {"params": [p1], "index": 1, "name": "other_1"},
        ],
        lr=lr,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=steps,
        beta1=None,
        weight_decay=0.0,
        factored=False,
        scale_lr_by_index=True,
        scale_lr_mean=0.0,
        scale_lr_std=0.5,
        scale_lr_mask=["layers"],
    )
    g0, g1 = opt.param_groups
    assert opt._scale_lr_applies(g0) is True
    assert opt._scale_lr_applies(g1) is False

    p0.grad = torch.zeros_like(p0)
    p1.grad = torch.zeros_like(p1)
    opt.step()
    assert g0.get("warmup_lr_effective") is True
    assert not g1.get("warmup_lr_effective")
    assert "warmup_lr" in g1
    prev = g1["warmup_lr_previous"]
    assert prev == pytest.approx(lr * float(g1["eps"][1]))

    # Broaden mask so previously unmatched group becomes matched.
    opt.set_scale_lr_config(mean=0.0, std=0.5, mask=["layers", "other"])
    assert opt._scale_lr_applies(g1) is True
    assert g1["warmup_lr_previous"] == pytest.approx(prev)
    assert "warmup_lr" in g1

    p0.grad = torch.zeros_like(p0)
    p1.grad = torch.zeros_like(p1)
    opt.step()
    assert g1.get("warmup_lr_effective") is True
    assert g1["warmup_start"] == pytest.approx(prev)
    assert g1["warmup_lr"] == pytest.approx(prev)
    eps1 = float(g1["eps"][1])
    fresh = opt._to_effective_lr(lr * eps1, g1)
    assert g1["warmup_lr"] != pytest.approx(fresh)


def test_completed_warmup_scale_change_ramps_from_current_lr():
    """After warmup reaches the base LR, a scale change must not restart at lr*eps1."""
    lr = 1e-4
    steps = 100
    p0 = torch.nn.Parameter(torch.ones(2))
    p1 = torch.nn.Parameter(torch.ones(2))
    opt = Adafactor(
        [
            {"params": [p0], "index": 0, "name": "layers_0"},
            {"params": [p1], "index": 1, "name": "layers_1"},
        ],
        lr=lr,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=steps,
        beta1=None,
        weight_decay=0.0,
        factored=False,
    )
    for _ in range(steps + 2):
        p0.grad = torch.zeros_like(p0)
        p1.grad = torch.zeros_like(p1)
        opt.step()

    g1 = opt.param_groups[1]
    assert g1["lr_mean"].item() == pytest.approx(lr)
    prev = g1["warmup_lr_previous"]
    assert prev == pytest.approx(lr)

    opt.set_scale_lr_config(mean=0.0, std=0.5, mask=None)
    opt.set_scale_lr_by_index(True)
    assert g1["warmup_lr_previous"] == pytest.approx(prev)
    assert opt.get_learning_rates()[1] == pytest.approx(lr)

    p0.grad = torch.zeros_like(p0)
    p1.grad = torch.zeros_like(p1)
    opt.step()
    eps1 = float(g1["eps"][1])
    assert g1["warmup_start"] == pytest.approx(prev)
    assert g1["warmup_lr"] == pytest.approx(prev)
    assert g1["warmup_lr"] != pytest.approx(lr * eps1)
    fresh = opt._to_effective_lr(lr * eps1, g1)
    assert g1["warmup_lr"] != pytest.approx(fresh)

    target = opt._to_effective_lr(lr, g1)
    p0.grad = torch.zeros_like(p0)
    p1.grad = torch.zeros_like(p1)
    opt.step()
    assert g1["warmup_lr"] != pytest.approx(lr * eps1)
    assert g1["warmup_lr"] < prev
    assert g1["warmup_lr"] > target


def test_narrow_scale_lr_retarget_does_not_explode():
    """mean=0, std=0.1 on 30 layers must not turn a retarget into a ~1e14 LR.

    Tail Gaussian weights are ~1e-22. Recovering the scheduled LR as
    ``effective / weight`` and then stepping by that unscaled delta made the
    next applied LR largely negative and destroyed the parameters.
    """
    n = 30
    lr = 1e-4
    params = []
    groups = []
    for i in range(n):
        param = torch.nn.Parameter(torch.ones(4))
        params.append(param)
        groups.append({"params": [param], "index": i, "name": f"layers_{i}"})
    opt = Adafactor(
        groups,
        lr=lr,
        relative_step=False,
        scale_parameter=False,
        warmup_init=True,
        warmup_steps=100,
        beta1=None,
        weight_decay=1e-2,
        factored=False,
        scale_lr_by_index=True,
        scale_lr_mean=15.0,
        scale_lr_std=0.25,
        scale_lr_mask=["layers"],
    )

    def step():
        for param in params:
            param.grad = torch.ones_like(param) * 1e-3
        opt.step()

    for _ in range(40):
        step()
    opt.set_scale_lr_config(0.0, 0.1, ["layers"])
    step()
    step()

    lrs = opt.get_learning_rates()
    assert min(lrs) > -1e-3
    assert max(lrs) < 1e-3
    for param in params:
        value = float(param.detach().float().pow(2).mean().sqrt())
        assert math.isfinite(value)
        assert value < 10.0
