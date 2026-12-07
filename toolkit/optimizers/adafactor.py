import math
from collections.abc import Sequence as AbcSequence
from typing import Iterable, List, Optional, Sequence, Tuple
import torch
from toolkit.optimizers.optimizer_utils import copy_stochastic, stochastic_grad_accummulation, update_parameter
from toolkit.print import print_acc
from toolkit.util.debug import is_debug_enabled
from optimum.quanto import QBytesTensor
import random


class Adafactor(torch.optim.Optimizer):
    """
    Adafactor implementation with stochastic rounding accumulation and stochastic rounding on apply.
    Modified from transformers Adafactor implementation to support stochastic rounding accumulation and apply.

    AdaFactor pytorch implementation can be used as a drop in replacement for Adam original fairseq code:
    https://github.com/pytorch/fairseq/blob/master/fairseq/optim/adafactor.py

    Paper: *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost* https://arxiv.org/abs/1804.04235 Note that
    `warmup_init` interpolates the group learning rate. `relative_step` does not change the learning rate.
    When `scale_parameter=True`, the applied update is capped so its RMS stays within
    `max_relative_update` of ``max(eps[1], param_rms)``. The learning rate itself stays absolute.

    Arguments:
        params (`Iterable[nn.parameter.Parameter]`):
            Iterable of parameters to optimize or dictionaries defining parameter groups.
        lr (`float`, *optional*, defaults to `1e-4`):
            Learning rate applied to the clipped update (see `_get_lr`).
            Warmup and index scaling may change the value used for the step.
            If `lr=None`, `_get_lr` treats it as `1.0` (footgun for the
            raw API; toolkit `get_optimizer` always passes a float).
            Parameter RMS does not scale this value.
        eps (`Tuple[float, float]`, *optional*, defaults to `(1e-30, 1e-3)`):
            Regularization constants for square gradient and parameter scale respectively
        clip_threshold (`float`, *optional*, defaults to 1.0):
            Threshold of root mean square of final gradient update
        decay_rate (`float`, *optional*, defaults to -0.8):
            Exponent for the second-moment time decay. Each step uses
            ``beta2t = 1.0 - step ** decay_rate`` (``step`` is already incremented;
            on step 1, ``beta2t`` is 0).
        beta1 (`float`, *optional*, defaults to `None`):
            Coefficient used for computing running averages of gradient
            (first moment, like in Adam). If not None, enables momentum.
            Suggested values when enabled: 0.9, 0.95 or 0.99 for smoother updates.
        beta2 (`float`, *optional*, defaults to 0.99):
            Stored second-moment coefficient on ``group["beta2"]``, updated by
            ``set_beta2``. ``get_beta2`` / ``get_mean_beta2`` return the applied
            ``beta2t`` from the last step (0 before the first step). ``step()``
            does not read ``group["beta2"]``; the second moment uses ``beta2t``
            from ``decay_rate``.
        rms_max_decay_rate (`float`, *optional*, defaults to `0.97`):
            Must satisfy ``0 < rms_max_decay_rate <= 1``.
            Decays the group running max of parameter RMS (``rms_max``) and grows the running min
            (``rms_min``) each step. Both are group metrics and do not change the learning rate.
            Adafactor-specific group metrics
            (``rms_ema``, ``lr_mean``, ``effective_lr``, ``effective_wd``, ``precond_gain``,
            ``momentum_gain``, etc.) live on ``param_groups``. Generic param/grad/Δp
            RMS metrics are collected outside via ``OptimizerStepMetrics``.
        weight_decay (`float`, *optional*, defaults to 0.0):
            Weight decay (L2 penalty). On resume this constructor value is kept when
            `weight_decay_increment` is ``0`` or ``None``. A non-zero increment keeps
            the checkpoint value, which `step()` has accumulated.
        weight_decay_increment (`float`, *optional*, defaults to 0.0):
            Value added to `weight_decay` once per optimizer step (applied after step updates,
            so it takes effect starting from the next step). After each increment,
            `weight_decay` is clamped to `[0, 1]`. ``0`` or ``None`` adds nothing.
        weight_decay_mode (`str`, *optional*, defaults to `"absolute"`):
            Weight decay mode: `"update_rms"` uses update RMS, `"param_rms"` uses parameter RMS,
            `"absolute"` uses decoupled factor `(1 - weight_decay * lr)`,
            `"constant"` uses factor `(1 - weight_decay)` (no `lr`).
            Note: `"update_rms"` and `"param_rms"` intentionally do not multiply by `lr` because
            they are designed as RMS-conditioned shrinkage modes with their own scale semantics.
        scale_parameter (`bool`, *optional*, defaults to `False`):
            If True, the update applied to the parameter is capped:
            ``update_rms <= max_relative_update * max(eps[1], param_rms)``,
            using the parameter RMS from before the step. The learning rate
            is not multiplied by parameter RMS. Weight decay is independent
            of this cap. Absolute weight decay uses the learning rate from
            `_get_lr` (without index scaling), not parameter RMS.
        max_relative_update (`float`, *optional*, defaults to `0.1`):
            Must be finite and ``> 0``. When `scale_parameter=True`, maximum
            applied update RMS as a fraction of ``max(eps[1], param_rms)``.
            Ignored when `scale_parameter=False`.
        relative_step (`bool`, *optional*, defaults to `False`):
            Accepted and stored on the param group. It does not change the learning rate.
            Not Hugging Face's time/step-decay schedule.
        warmup_init (`bool`, *optional*, defaults to `False`):
            When True, the group learning rate `lr` is approached smoothly: one interpolation segment per change of
            `lr`, progress tracked once per group per step (see `_global_lr`). Works with both `relative_step=True` and
            manual mode (`relative_step=False`). If `lr` changes during a segment (e.g. via `set_lr`), a new segment
            starts from the current interpolated level toward the new `lr` (up or down). Each param group stops
            warmup independently when it reaches its own target LR (effective LR after `scale_lr_by_index` when
            enabled). Runtime toggling of `warmup_init` is not supported.
        warmup_steps (`int`, *optional*, defaults to `100`):
            When `warmup_init=True`, number of optimizer steps to interpolate each warmup segment from its start
            toward `lr`. Progress is advanced once per group per `step()` (see `_warmup_update_group`).
        warmup_boost (`float`, *optional*, defaults to `1.0`):
            When `warmup_init=True`, overshoot factor for the warmup interpolation target. Must be ``> 0``.
            For an upward segment the ramp aims at ``lr * warmup_boost``; for a downward segment at
            ``lr / warmup_boost``. When the segment ends (``stop_warmup``), the applied LR snaps to the
            real scheduled ``lr``. With ``warmup_boost=1`` behavior matches an unboosted ramp.
        do_parameter_swapping (`bool`, *optional*, defaults to `False`):
            If True, at init calls `enable_parameter_swapping`, which deactivates all params then
            re-enables a random subset. Not automatic every `step()`; further reshuffles only via
            `swap_parameters()` / `enable_parameter_swapping()`.
        parameter_swapping_factor (`float`, *optional*, defaults to `0.1`):
            Fraction of total `numel` kept `requires_grad=True` after a swap.
        stochastic_accumulation (`bool`, *optional*, defaults to `True`):
            If True, register post-accumulate grad hooks on non-fp32 trainable params
            (stochastic grad accumulation).
        stochastic_rounding (`bool`, *optional*, defaults to `True`):
            If True, write updates via `copy_stochastic`; else `update_parameter`.
        factored (`bool | None`, *optional*, defaults to `None`):
            If True, use factored second-moment (row/col) for all parameters. If False, use full second-moment.
            If None, auto-detect: use factored for parameters with 2+ dimensions (current default behavior).
        scale_lr_by_index (`bool`, *optional*, defaults to `False`):
            If True, scales `base_lr` by a truncated-Gaussian weight over group
            ``index`` in ``0 .. _max_index`` (requires at least one indexed group
            and ``max_index > 0``). Weights are max-normalized (``/ max``) so
            the peak is 1. Weight decay is not index-scaled.
            Independent of `relative_step`. When True, `scale_lr_mean` and
            `scale_lr_std` are required (finite; std ``> 0``).
        scale_lr_mean (`float`, *optional*, defaults to `None`):
            Gaussian mean in layer-index space. Required when `scale_lr_by_index=True`.
        scale_lr_std (`float`, *optional*, defaults to `None`):
            Gaussian std on the normalized ``[0, 1]`` index axis. Required when
            `scale_lr_by_index=True`; must be finite and ``> 0``.
        scale_lr_mask (`Sequence[str]`, *optional*, defaults to `None`):
            Case-sensitive substring OR filter on ``group["name"]``. ``None`` or
            ``[]`` applies to all indexed groups; non-empty mask requires a name
            and at least one substring match. Unmatched / unindexed groups keep
            the original LR.

    This implementation handles low-precision (FP16, bfloat) values, but we have not thoroughly tested.

    Recommended T5 finetuning settings (https://discuss.huggingface.co/t/t5-finetuning-tips/684/3):

        - Training without LR warmup or clip_threshold is not recommended.

           - use scheduled LR warm-up to fixed LR
           - use clip_threshold=1.0 (https://arxiv.org/abs/1804.04235)
        - Disable relative updates
        - `scale_parameter` caps the applied update; it does not scale the learning rate
        - Additional optimizer operations like gradient clipping should not be used alongside Adafactor

    Example:

    ```python
    Adafactor(model.parameters(), scale_parameter=False, relative_step=False, warmup_init=False, lr=1e-3)
    ```

    Note: Hugging Face docs sometimes show ``lr=None`` with ``AdafactorSchedule``. That combination is
    **not** equivalent here: this fork has no HF time-based relative schedule, and ``lr=None`` becomes
    ``base_lr=1.0`` in `_get_lr`. Prefer an explicit float ``lr``.

    Usage:

    ```python
    # replace AdamW with Adafactor
    optimizer = Adafactor(
        model.parameters(),
        lr=1e-3,
        eps=(1e-30, 1e-3),
        clip_threshold=1.0,
        beta1=None,
        beta2=0.99,
        weight_decay=0.0,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )
    ```
    """

    _WEIGHT_DECAY_MODES = ("update_rms", "param_rms", "absolute", "constant")
    _DIRECTION_EMA_SAMPLE = 1024

    def __init__(
        self,
        params,
        lr=1e-4,
        eps: Tuple[float, float] = (1e-30, 1e-3),
        clip_threshold=1.0,
        decay_rate=-0.8,
        beta1=None,
        beta2=0.99,
        rms_max_decay_rate=0.97,
        weight_decay=0.0,
        weight_decay_increment=0.0,
        weight_decay_mode: str = "absolute",
        scale_parameter=False,
        max_relative_update: float = 0.1,
        relative_step=False,
        warmup_init=False,
        warmup_steps: int = 100,
        warmup_boost: float = 1.0,
        do_parameter_swapping=False,
        parameter_swapping_factor=0.1,
        stochastic_accumulation=True,
        stochastic_rounding=True,
        factored=None,
        scale_lr_by_index: bool = False,
        scale_lr_mean: Optional[float] = None,
        scale_lr_std: Optional[float] = None,
        scale_lr_mask: Optional[Sequence[str]] = None,
    ):
        weight_decay_mode = self._validate_weight_decay_mode(weight_decay_mode)
        eps = self._normalize_eps(eps)
        rms_max_decay_rate = float(rms_max_decay_rate)
        if not (0.0 < rms_max_decay_rate <= 1.0):
            raise ValueError(
                f"rms_max_decay_rate must satisfy 0 < rms_max_decay_rate <= 1, "
                f"got rms_max_decay_rate={rms_max_decay_rate}"
            )
        warmup_boost = float(warmup_boost)
        if not (warmup_boost > 0.0):
            raise ValueError(
                f"warmup_boost must be > 0, got warmup_boost={warmup_boost}"
            )
        max_relative_update = float(max_relative_update)
        if not (math.isfinite(max_relative_update) and max_relative_update > 0.0):
            raise ValueError(
                f"max_relative_update must be finite and > 0, "
                f"got max_relative_update={max_relative_update}"
            )
        defaults = {
            "lr": lr,
            "eps": eps,
            "clip_threshold": clip_threshold,
            "decay_rate": decay_rate,
            "beta1": beta1,
            "beta2": beta2,
            "rms_max_decay_rate": rms_max_decay_rate,
            "weight_decay": weight_decay,
            "weight_decay_increment": weight_decay_increment,
            "weight_decay_mode": weight_decay_mode,
            "scale_parameter": scale_parameter,
            "max_relative_update": max_relative_update,
            "relative_step": relative_step,
            "warmup_init": warmup_init,
            "warmup_steps": warmup_steps,
            "warmup_boost": warmup_boost,
            "factored": factored,
        }
        super().__init__(params, defaults)

        for group in self.param_groups:
            group["eps"] = self._normalize_eps(group.get("eps", eps), fallback_eps1=eps[1])
            group.setdefault("warmup_active", False)

        self._init_scale_lr_by_index(
            scale_lr_by_index,
            scale_lr_mean,
            scale_lr_std,
            scale_lr_mask,
        )

        # Store config reapplied after load_state_dict (checkpoint param_groups may omit keys).
        self._lr = lr
        self._eps = eps
        self._clip_threshold = clip_threshold
        self._rms_max_decay_rate = rms_max_decay_rate
        self._weight_decay = weight_decay
        self._weight_decay_increment = weight_decay_increment
        self._weight_decay_mode = weight_decay_mode
        self._scale_parameter = scale_parameter
        self._max_relative_update = max_relative_update
        self._relative_step = relative_step
        self._warmup_init = warmup_init
        self._warmup_steps = warmup_steps
        self._warmup_boost = warmup_boost
        self._decay_rate = decay_rate
        self._beta1 = beta1
        self._beta2 = beta2
        self._factored = factored
        self.is_stochastic_rounding_accumulation = False
        self.stochastic_rounding = stochastic_rounding

        # Clear any prior Adafactor stochastic accum hooks on these params, then
        # optionally register fresh ones (avoids stacking on optimizer rebuild).
        for group in self.param_groups:
            for param in group["params"]:
                prev = getattr(param, "_adafactor_stoch_hook", None)
                if prev is not None:
                    prev.remove()
                    delattr(param, "_adafactor_stoch_hook")
                if (
                    stochastic_accumulation
                    and param.requires_grad
                    and param.dtype != torch.float32
                ):
                    self.is_stochastic_rounding_accumulation = True
                    param._adafactor_stoch_hook = param.register_post_accumulate_grad_hook(
                        stochastic_grad_accummulation
                    )
    
        self.do_parameter_swapping = do_parameter_swapping
        self.parameter_swapping_factor = parameter_swapping_factor
        self._total_parameter_size = 0
        # count total parameters
        for group in self.param_groups:
            for param in group['params']:
                self._total_parameter_size += torch.numel(param)
        # pretty print total parameters with comma separation
        print(f"Total training parameters: {self._total_parameter_size:,}")
        
        # needs to be enabled to count parameters
        if self.do_parameter_swapping:
            self.enable_parameter_swapping(self.parameter_swapping_factor)

    def set_lr(self, value: float) -> None:
        """Update lr at runtime (e.g. from UI). Preserves per-group lr ratios."""
        old = self._lr
        if old is None or old == 0:
            nums = [float(g["lr"]) for g in self.param_groups if g.get("lr") is not None]
            old = max(nums) if nums else 1.0
        if old == 0:
            old = 1.0  # e.g. prior set_lr(0) left all groups at 0
        scale = value / old
        for group in self.param_groups:
            if group.get("lr") is not None:
                group["lr"] = group["lr"] * scale
            else:
                group["lr"] = value
        self._lr = value
        if is_debug_enabled():
            print_acc(f"Adafactor: applied runtime lr={value}")

    @staticmethod
    def _validate_scale_lr_mask(
        mask: Optional[Sequence[str]],
    ) -> Optional[Tuple[str, ...]]:
        if mask is None:
            return None
        if isinstance(mask, (str, bytes)) or not isinstance(mask, AbcSequence):
            raise ValueError(
                "scale_lr_mask must be a sequence of non-empty strings"
            )
        out: List[str] = []
        for item in mask:
            if not isinstance(item, str) or item == "":
                raise ValueError(
                    "scale_lr_mask must be a sequence of non-empty strings"
                )
            out.append(item)
        return tuple(out)

    @staticmethod
    def _validate_scale_lr_mean_std(
        mean: Optional[float],
        std: Optional[float],
        *,
        required: bool,
    ) -> Tuple[Optional[float], Optional[float]]:
        if mean is None and std is None:
            if required:
                raise ValueError(
                    "scale_lr_by_index=True requires finite scale_lr_mean and "
                    "scale_lr_std > 0"
                )
            return None, None
        if mean is None or std is None:
            raise ValueError(
                "scale_lr_mean and scale_lr_std must both be provided "
                "(finite mean; std finite and > 0)"
            )
        mean_f = float(mean)
        std_f = float(std)
        if not math.isfinite(mean_f):
            raise ValueError(
                f"scale_lr_mean must be finite, got scale_lr_mean={mean}"
            )
        if not math.isfinite(std_f) or std_f <= 0.0:
            raise ValueError(
                f"scale_lr_std must be finite and > 0, got scale_lr_std={std}"
            )
        return mean_f, std_f

    @staticmethod
    def _compute_gaussian_lr_weights(
        ntt: int, mean: float, std: float, dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        """Truncated-normal weights on ``0..ntt-1``, max-normalized so the peak is 1.

        Truncated-normal PDF on ``[0, 1]`` (CPU, no extension import); ``w = raw / max``.
        ``mean`` is in index/slot space; ``std`` is on the normalized ``[0, 1]`` axis.
        """
        if ntt < 2:
            raise ValueError(f"gaussian LR lookup requires ntt >= 2, got ntt={ntt}")
        denom = float(ntt - 1)
        # Index identity needs a counting dtype (int/float32); ntt≈1000 is not exact in bf16.
        t = torch.arange(ntt, device="cpu").to(torch.float32) / denom
        mu_normalized = float(mean) / denom
        sigma = float(std)
        z_lower = (0.0 - mu_normalized) / sigma
        z_upper = (1.0 - mu_normalized) / sigma
        cdf_upper = 0.5 * (1.0 + math.erf(z_upper / math.sqrt(2.0)))
        cdf_lower = 0.5 * (1.0 + math.erf(z_lower / math.sqrt(2.0)))
        normalization = cdf_upper - cdf_lower
        z = (t - mu_normalized) / sigma
        phi = torch.exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi)
        raw = phi / (sigma * normalization + 1e-8)
        safe_raw = torch.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        max_value = safe_raw.max().clamp(min=1e-8)
        pdf = (safe_raw / max_value).clamp_(0.0, 1.0)
        if dtype is not None:
            pdf = pdf.to(dtype)
        return pdf

    def _rebuild_scale_lr_lookup(self) -> None:
        self._scale_lr_lookup = None
        if (
            not self.scale_lr_by_index
            or self._max_index is None
            or self.scale_lr_mean is None
            or self.scale_lr_std is None
        ):
            return
        ntt = int(self._max_index) + 1
        pdf_dtype = None
        for group in self.param_groups:
            for p in group["params"]:
                pdf_dtype = p.dtype
                break
            if pdf_dtype is not None:
                break
        self._scale_lr_lookup = self._compute_gaussian_lr_weights(
            ntt, float(self.scale_lr_mean), float(self.scale_lr_std), dtype=pdf_dtype
        )

    @staticmethod
    def _scale_mask_key(mask: Optional[Sequence[str]]) -> Tuple[str, ...]:
        """Normalize ``None`` and empty masks to one key. Both mean 'scale every group'."""
        if not mask:
            return ()
        return tuple(mask)

    def _scale_lr_fingerprint(
        self,
    ) -> Tuple[bool, Optional[float], Optional[float], Tuple[str, ...]]:
        """Identity of the Gaussian scale config that warmup segments depend on."""
        return (
            bool(self.scale_lr_by_index),
            self.scale_lr_mean,
            self.scale_lr_std,
            self._scale_mask_key(self.scale_lr_mask),
        )

    def _scale_lr_config_is_current(
        self,
        enabled: bool,
        mean: Optional[float],
        std: Optional[float],
        mask: Optional[Tuple[str, ...]],
    ) -> bool:
        if not hasattr(self, "scale_lr_by_index"):
            return False
        return self._scale_lr_fingerprint() == (
            bool(enabled),
            mean,
            std,
            self._scale_mask_key(mask),
        )

    def _init_scale_lr_by_index(
        self,
        scale_lr_by_index: bool,
        scale_lr_mean: Optional[float] = None,
        scale_lr_std: Optional[float] = None,
        scale_lr_mask: Optional[Sequence[str]] = None,
    ) -> None:
        """Enable index-based Gaussian LR scaling and resolve max_index.

        Same effective config is a no-op: warmup keys are left untouched.
        A real change only updates the scale fields. The next warmup step
        opens a segment from ``warmup_lr_previous`` when the fingerprint differs.
        """
        enabled = bool(scale_lr_by_index)
        mean, std = self._validate_scale_lr_mean_std(
            scale_lr_mean, scale_lr_std, required=enabled
        )
        mask = self._validate_scale_lr_mask(scale_lr_mask)
        if self._scale_lr_config_is_current(enabled, mean, std, mask):
            return
        self.scale_lr_mean = mean
        self.scale_lr_std = std
        self.scale_lr_mask = mask
        self.scale_lr_by_index = enabled
        self._max_index = None
        self._scale_lr_lookup = None
        if not enabled:
            return
        indices = [
            int(group["index"])
            for group in self.param_groups
            if "index" in group
        ]
        if not indices:
            raise ValueError(
                "scale_lr_by_index=True but no param_group has 'index'; "
                "cannot determine max_index"
            )
        max_index = max(indices)
        if max_index <= 0:
            raise ValueError(
                f"scale_lr_by_index=True requires max_index > 0, got max_index={max_index}"
            )
        self._max_index = max_index
        self._rebuild_scale_lr_lookup()

    def _scale_lr_applies(self, group) -> bool:
        """True when Gaussian LR scaling should modify this group's LR."""
        if not self.scale_lr_by_index or "index" not in group:
            return False
        mask = self.scale_lr_mask
        if not mask:
            return True
        name = group.get("name")
        if not isinstance(name, str):
            return False
        return any(substr in name for substr in mask)

    def _index_lr_multiplier(self, group) -> float:
        """Gaussian LR weight for ``group``, or ``1.0`` when scaling does not apply."""
        if not self._scale_lr_applies(group):
            return 1.0
        if self._scale_lr_lookup is None or self._max_index is None:
            return 1.0
        idx = int(group["index"])
        if idx < 0:
            idx = 0
        elif idx > self._max_index:
            idx = self._max_index
        return float(self._scale_lr_lookup[idx].item())

    def _to_effective_lr(self, base_lr: float, group) -> float:
        """Apply Gaussian LR scaling to ``base_lr``, or return it unchanged."""
        if not self._scale_lr_applies(group):
            return base_lr
        return base_lr * self._index_lr_multiplier(group) + float(group["eps"][0])

    def set_scale_lr_by_index(self, value: bool) -> None:
        """Enable/disable index-based LR scaling at runtime (e.g. from UI)."""
        before = self._scale_lr_fingerprint()
        self._init_scale_lr_by_index(
            bool(value),
            self.scale_lr_mean,
            self.scale_lr_std,
            self.scale_lr_mask,
        )
        if self._scale_lr_fingerprint() == before:
            return
        if is_debug_enabled():
            print_acc(
                f"Adafactor: applied runtime scale_lr_by_index={self.scale_lr_by_index}"
            )

    def set_scale_lr_config(
        self,
        mean: Optional[float],
        std: Optional[float],
        mask: Optional[Sequence[str]],
    ) -> None:
        """Atomically update Gaussian LR mean/std/mask and rebuild the lookup."""
        before = self._scale_lr_fingerprint()
        self._init_scale_lr_by_index(
            self.scale_lr_by_index,
            mean,
            std,
            mask,
        )
        if self._scale_lr_fingerprint() == before:
            return
        if is_debug_enabled():
            print_acc(
                f"Adafactor: applied runtime scale_lr_config "
                f"mean={self.scale_lr_mean} std={self.scale_lr_std} "
                f"mask={self.scale_lr_mask}"
            )

    def set_weight_decay(self, value: float) -> None:
        """Update weight_decay at runtime (e.g. from UI)."""
        self._weight_decay = value
        for group in self.param_groups:
            group["weight_decay"] = value
        if is_debug_enabled():
            print_acc(f"Adafactor: applied runtime weight_decay={value}")

    def set_weight_decay_increment(self, value: float) -> None:
        """Update weight_decay_increment at runtime (e.g. from UI)."""
        self._weight_decay_increment = value
        for group in self.param_groups:
            group["weight_decay_increment"] = value
        if is_debug_enabled():
            print_acc(f"Adafactor: applied runtime weight_decay_increment={value}")

    def set_weight_decay_mode(self, value: str) -> None:
        """Update weight_decay_mode at runtime (e.g. from UI)."""
        mode = self._validate_weight_decay_mode(value)
        self._weight_decay_mode = mode
        for group in self.param_groups:
            group["weight_decay_mode"] = mode
        if is_debug_enabled():
            print_acc(f"Adafactor: applied runtime weight_decay_mode={mode}")

    def set_beta1(self, value: float | None) -> None:
        """Update beta1 at runtime (e.g. from UI). None disables momentum."""
        self._beta1 = value
        for group in self.param_groups:
            group["beta1"] = value
        if is_debug_enabled():
            print_acc(f"Adafactor: applied runtime beta1={value}")

    def set_beta2(self, value: float) -> None:
        """Update beta2 at runtime (e.g. from UI)."""
        self._beta2 = value
        for group in self.param_groups:
            group["beta2"] = value
        if is_debug_enabled():
            print_acc(f"Adafactor: applied runtime beta2={value}")

    def state_dict(self):
        return super().state_dict()

    def load_state_dict(self, state_dict):
        config_keys = (
            "lr",
            "eps",
            "clip_threshold",
            "rms_max_decay_rate",
            "weight_decay_increment",
            "weight_decay_mode",
            "scale_parameter",
            "max_relative_update",
            "relative_step",
            "warmup_init",
            "warmup_steps",
            "warmup_boost",
            "decay_rate",
            "beta1",
            "beta2",
            "factored",
        )
        # Keep current run configuration as source of truth on resume.
        current_group_configs = []
        for group in self.param_groups:
            cfg = {}
            for key in config_keys:
                if key in group:
                    cfg[key] = group[key]
            if "weight_decay" in group:
                cfg["weight_decay"] = group["weight_decay"]
            current_group_configs.append(cfg)

        sd = dict(state_dict)  # do not mutate caller
        sd.pop("adafactor_stagnation", None)

        super().load_state_dict(sd)

        # Reapply current run config with per-group priority over checkpoint values.
        for idx, group in enumerate(self.param_groups):
            current_cfg = current_group_configs[idx] if idx < len(current_group_configs) else {}
            for key in config_keys:
                if key in current_cfg:
                    group[key] = current_cfg[key]
                elif key in self.defaults:
                    group.setdefault(key, self.defaults[key])
            # A non-zero increment accumulates weight_decay across steps, so resume
            # keeps the checkpoint total. Zero or None means the constructor value.
            increment = group.get("weight_decay_increment", 0.0)
            if (
                self._weight_decay_increment_is_static(increment)
                or "weight_decay" not in group
            ):
                if "weight_decay" in current_cfg:
                    group["weight_decay"] = current_cfg["weight_decay"]
                elif "weight_decay" in self.defaults:
                    group["weight_decay"] = self.defaults["weight_decay"]
            group["eps"] = self._normalize_eps(group.get("eps", self._eps), fallback_eps1=self._eps[1])
            group.pop("instability_score", None)
            group.pop("emergency_brake", None)
            group.pop("min_lr", None)
            group.pop("beta2_effective", None)
            group.pop("gns", None)

        self._migrate_optimizer_state_buffers()

    @staticmethod
    def _weight_decay_increment_is_static(increment) -> bool:
        """True when weight decay is the constructor value, not a running total."""
        return increment is None or float(increment) == 0.0

    @classmethod
    def _validate_weight_decay_mode(cls, value: str) -> str:
        if value not in cls._WEIGHT_DECAY_MODES:
            raise ValueError(
                f"Invalid weight_decay_mode '{value}'. "
                f"Expected one of: {', '.join(cls._WEIGHT_DECAY_MODES)}"
            )
        return value

    @staticmethod
    def _normalize_eps(
        eps: Tuple[float, float] | List[float] | float,
        fallback_eps1: float = 1e-3,
    ) -> Tuple[float, float]:
        if isinstance(eps, (tuple, list)):
            if len(eps) != 2:
                raise ValueError(
                    f"Invalid eps '{eps}'. Expected a tuple/list of two floats: (eps0, eps1)."
                )
            return float(eps[0]), float(eps[1])
        return float(eps), float(fallback_eps1)

    @staticmethod
    def _ensure_second_moment_state(state, factored, param_shape, like):
        """Create/reshape factored or full second-moment buffers; drop the opposite keys."""
        if factored:
            row_shape = param_shape[:-1]
            col_shape = param_shape[:-2] + param_shape[-1:]
            if (
                "exp_avg_sq_row" not in state
                or state["exp_avg_sq_row"].shape != row_shape
            ):
                state["exp_avg_sq_row"] = torch.zeros(
                    row_shape, device=like.device, dtype=like.dtype
                )
            else:
                state["exp_avg_sq_row"] = state["exp_avg_sq_row"].to(like)
            if (
                "exp_avg_sq_col" not in state
                or state["exp_avg_sq_col"].shape != col_shape
            ):
                state["exp_avg_sq_col"] = torch.zeros(
                    col_shape, device=like.device, dtype=like.dtype
                )
            else:
                state["exp_avg_sq_col"] = state["exp_avg_sq_col"].to(like)
            state.pop("exp_avg_sq", None)
        else:
            if (
                "exp_avg_sq" not in state
                or state["exp_avg_sq"].shape != like.shape
            ):
                state["exp_avg_sq"] = torch.zeros_like(like)
            else:
                state["exp_avg_sq"] = state["exp_avg_sq"].to(like)
            state.pop("exp_avg_sq_row", None)
            state.pop("exp_avg_sq_col", None)

    def _migrate_optimizer_state_buffers(self):
        """Add or reset momentum buffers after load when optimizer_params changed."""
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if not state:
                    continue

                factored, use_first_moment = self._get_options(group, p.shape)
                ref = p.data if p.dtype == torch.float32 else p.data.float()

                if use_first_moment:
                    if (
                        "exp_avg" not in state
                        or state["exp_avg"].shape != ref.shape
                    ):
                        state["exp_avg"] = torch.zeros_like(ref)
                else:
                    state.pop("exp_avg", None)

                self._ensure_second_moment_state(state, factored, p.shape, ref)
                self._migrate_direction_ema(state, p)

    def enable_parameter_swapping(self, parameter_swapping_factor=0.1):
        self.do_parameter_swapping = True
        self.parameter_swapping_factor = parameter_swapping_factor
        # call it an initial time
        self.swap_parameters()
                    
    def swap_parameters(self):
        all_params = []
        # deactivate all parameters
        for group in self.param_groups:
            for param in group['params']:
                param.requires_grad_(False)
                # remove any grad
                param.grad = None
                all_params.append(param)
        # shuffle all parameters
        random.shuffle(all_params)
        
        # keep activating parameters until we are going to go over the target parameters
        target_parameters = max(1, int(self._total_parameter_size * self.parameter_swapping_factor))
        total_parameters = 0
        for param in all_params:
            param.requires_grad_(True)
            total_parameters += torch.numel(param)
            if total_parameters >= target_parameters:
                break

    def set_warmup_steps(self, value: int) -> None:
        """Update warmup_steps at runtime (e.g. from UI)."""
        self._warmup_steps = value
        for group in self.param_groups:
            group["warmup_steps"] = value
        if is_debug_enabled():
            print_acc(f"Adafactor: applied runtime warmup_steps={value}")

    def set_warmup_boost(self, value: float) -> None:
        """Update warmup_boost at runtime (e.g. from UI)."""
        value = float(value)
        if not (value > 0.0):
            raise ValueError(f"warmup_boost must be > 0, got warmup_boost={value}")
        self._warmup_boost = value
        for group in self.param_groups:
            group["warmup_boost"] = value
        if is_debug_enabled():
            print_acc(f"Adafactor: applied runtime warmup_boost={value}")

    def _global_lr(self) -> None:
        """Once per optimizer step: group-level warmup before any per-parameter _get_lr.

        Each group advances and completes its warmup segment independently.
        """
        groups = self.param_groups
        if not groups:
            return
        for group in groups:
            if not group.get("warmup_init"):
                continue
            self._warmup_update_group(group)

    @staticmethod
    def scheduled_lr_changed(new_lr: float | None, old_lr: float | None) -> bool:
        """True if scheduled group lr should be treated as changed (``math.isclose`` with fixed tolerances)."""
        if new_lr is None or old_lr is None:
            return new_lr != old_lr
        return not math.isclose(new_lr, old_lr, rel_tol=1e-7, abs_tol=1e-12)

    def stop_warmup(self, param_group):
        param_group["warmup_active"] = False
        for k in (
            "warmup_progress",
            "warmup_delta",
            "warmup_start",
            "warmup_start_unscaled",
            "warmup_lr",
            "warmup_lr_unscaled",
            "warmup_interp",
            "warmup_lr_effective",
            "warmup_complete_pending_cleanup",
        ):
            param_group.pop(k, None)

        lr = param_group.get("lr")
        if lr is not None:
            param_group["warmup_lr_previous"] = self._to_effective_lr(lr, param_group)
            # Scheduled LR at the snap. The next segment reads this instead of
            # dividing the effective LR by the Gaussian weight.
            param_group["warmup_lr_unscaled"] = float(lr)

        if is_debug_enabled():
            print_acc(f"Adafactor: warmup stopped")

    def _warmup_update_group(self, group) -> None:
        """Advance group warmup by one optimizer step.

        Starts a new segment when ``group["lr"]``, ``warmup_steps``, ``warmup_boost``,
        or the scale fingerprint (``by_index`` / mean / std / mask) changes.
        Segment: linear ramp stored in ``warmup_lr``. ``warmup_delta`` is always the
        scheduled per-step change. When ``scale_lr_by_index`` applies, ``warmup_start``
        and ``warmup_interp`` are effective LRs, and the applied value is the
        interpolation between them; ``warmup_lr_unscaled`` advances by ``warmup_delta``.
        ``_get_lr`` must not scale ``warmup_lr`` again (``warmup_lr_effective``).
        A new effective segment takes its scheduled start from ``warmup_lr_unscaled``
        (or from the raw previous LR). It does not divide the effective LR by the
        Gaussian weight.
        A scale change keeps ``warmup_lr_previous`` so the applied LR continues from
        the current level. Completion is per-group when ``warmup_lr`` reaches
        ``warmup_interp`` (or ``warmup_steps`` as a cap); cleanup runs on the next
        step via ``stop_warmup``.
        """
        scale_fp = self._scale_lr_fingerprint()
        stored_fp = group.get("warmup_scale_fp", None)
        scale_changed = stored_fp is not None and stored_fp != scale_fp
        if scale_changed and group.get("warmup_complete_pending_cleanup", False):
            # stop_warmup would snap warmup_lr_previous onto the new effective target.
            group.pop("warmup_complete_pending_cleanup", None)
        elif group.pop("warmup_complete_pending_cleanup", False):
            self.stop_warmup(group)

        lr_target = group["lr"]
        if lr_target is None:
            # No explicit LR target in this mode.
            group["warmup_active"] = False
            group.pop("warmup_lr", None)
            group.pop("warmup_lr_unscaled", None)
            group.pop("warmup_lr_effective", None)
            group["warmup_lr_previous"] = group.get("warmup_lr_previous", 1.0)
            group["warmup_scale_fp"] = scale_fp
            return

        use_effective = self._scale_lr_applies(group)

        lr_target_old = group.get("warmup_target", 0.0)
        warmup_steps = int(group["warmup_steps"])
        if warmup_steps <= 0:
            group["warmup_active"] = False
            if use_effective:
                eff = self._to_effective_lr(lr_target, group)
                group["warmup_lr"] = eff
                group["warmup_lr_unscaled"] = lr_target
                group["warmup_lr_previous"] = eff
                group["warmup_lr_effective"] = True
            else:
                group["warmup_lr"] = lr_target
                group["warmup_lr_previous"] = lr_target
                group.pop("warmup_lr_unscaled", None)
                group.pop("warmup_lr_effective", None)
            group["warmup_scale_fp"] = scale_fp
            return

        warmup_steps_old = group.get("warmup_steps_old", 0)
        boost = float(group["warmup_boost"])
        boost_old = group.get("warmup_boost_old", None)

        if (
            self.scheduled_lr_changed(lr_target, lr_target_old)
            or warmup_steps != warmup_steps_old
            or boost_old is None
            or boost != boost_old
            or scale_changed
        ):
            if "warmup_lr_previous" in group:
                if use_effective:
                    prev = group["warmup_lr_previous"]
                    tracked = group.get("warmup_lr_unscaled")
                    if tracked is not None and math.isfinite(float(tracked)):
                        lr_start_u = float(tracked)
                    elif group.get("warmup_lr_effective"):
                        lr_start_u = float(lr_target)
                    else:
                        lr_start_u = float(prev)
                    lr_start = prev
                else:
                    lr_start_u = group["warmup_lr_previous"]
                    lr_start = lr_start_u
            else:
                lr_start_u = lr_target * group["eps"][1]
                lr_start = (
                    self._to_effective_lr(lr_start_u, group)
                    if use_effective
                    else lr_start_u
                )

            if lr_target > lr_start_u:
                lr_interp_u = lr_target * boost
            elif lr_target < lr_start_u:
                lr_interp_u = lr_target / boost
            else:
                lr_interp_u = lr_target

            delta_ref = (lr_interp_u - lr_start_u) / warmup_steps
            lr_interp = (
                self._to_effective_lr(lr_interp_u, group)
                if use_effective
                else lr_interp_u
            )

            group["warmup_active"] = True
            group["warmup_start"] = lr_start
            group["warmup_start_unscaled"] = lr_start_u
            group["warmup_target"] = lr_target
            group["warmup_interp"] = lr_interp
            group["warmup_progress"] = 0
            group["warmup_delta"] = delta_ref
            group["warmup_steps_old"] = warmup_steps
            group["warmup_boost_old"] = boost
            group["warmup_scale_fp"] = scale_fp
            group["warmup_lr_effective"] = use_effective
            if not use_effective:
                group.pop("warmup_lr_unscaled", None)

            if is_debug_enabled():
                direction = "up" if lr_target > lr_start_u else "down"
                print_acc(
                    f"Adafactor: base_lr changed ({lr_start:.2e} -> interp {lr_interp:.2e}, "
                    f"target {lr_target:.2e}, {direction}), starting warmup"
                )
        elif stored_fp is None:
            group["warmup_scale_fp"] = scale_fp

        if group.get("warmup_active", False):
            warmup_start = group["warmup_start"]
            warmup_progress = group["warmup_progress"]
            warmup_delta = group["warmup_delta"]
            warmup_steps = group["warmup_steps"]
            lr_interp = group["warmup_interp"]

            applied_delta = warmup_delta
            if group.get("warmup_lr_effective"):
                # warmup_start/interp are effective; warmup_delta stays scheduled.
                applied_delta = (lr_interp - warmup_start) / warmup_steps
                start_u = group.get("warmup_start_unscaled")
                if start_u is not None:
                    group["warmup_lr_unscaled"] = (
                        start_u + warmup_progress * warmup_delta
                    )
            group["warmup_lr"] = warmup_start + warmup_progress * applied_delta
            group["warmup_progress"] += 1

            warmup_lr = group["warmup_lr"]
            if applied_delta >= 0:
                reached = warmup_lr >= lr_interp
            else:
                reached = warmup_lr <= lr_interp

            if reached or group["warmup_progress"] >= warmup_steps:
                group["warmup_active"] = False
                group["warmup_complete_pending_cleanup"] = True

        if "warmup_lr" in group:
            group["warmup_lr_previous"] = group["warmup_lr"]

    def _get_lr(self, param_group, *, apply_index_scale: bool = True):
        """
        Compute the learning rate for this parameter group.

        Group lr may be warmup_lr when warmup_init=True; see _global_lr.
        The returned value is absolute. ``relative_step`` does not change it.

        When ``apply_index_scale`` is False, returns the corresponding LR before Gaussian
        index weighting (used by absolute weight decay). Zero Gaussian weights are handled
        without division or inversion.

        Returns:
            float: learning rate for this parameter
        """
        # Extract LR config parameters
        if "warmup_lr" in param_group:
            if param_group.get("warmup_lr_effective"):
                if apply_index_scale:
                    base_lr = param_group["warmup_lr"]
                else:
                    base_lr = param_group.get(
                        "warmup_lr_unscaled", param_group["warmup_lr"]
                    )
            else:
                base_lr = param_group["warmup_lr"]
                if apply_index_scale:
                    if base_lr is None:
                        base_lr = 1.0
                    base_lr = self._to_effective_lr(base_lr, param_group)
            if base_lr is None:
                base_lr = 1.0
        else:
            base_lr = param_group["lr"]
            if base_lr is None:
                # lr=None is treated as base_lr=1.0.
                base_lr = 1.0
            if apply_index_scale:
                base_lr = self._to_effective_lr(base_lr, param_group)

        return base_lr

    def _cap_relative_update(self, update, update_rms, param_rms, group):
        """Bound applied update RMS when parameter scaling is enabled.

        ``update_rms <= max_relative_update * max(eps[1], param_rms)``.
        When ``scale_parameter`` is true the returned update is a new tensor,
        so a momentum buffer aliased by ``update`` is not rescaled in place.
        A non-finite parameter RMS falls back to ``eps[1]``. A non-finite
        update RMS, a zero update RMS, or an update already within the cap
        keeps scale 1. Weight decay is applied by the caller to the returned RMS.
        """
        if not group["scale_parameter"]:
            return update, update_rms

        if not isinstance(update_rms, torch.Tensor):
            update_rms = update.new_tensor(float(update_rms))
        else:
            update_rms = update_rms.detach().to(
                device=update.device, dtype=update.dtype
            ).reshape(())
        if not isinstance(param_rms, torch.Tensor):
            param_rms = update.new_tensor(float(param_rms))
        else:
            param_rms = param_rms.detach().to(
                device=update.device, dtype=update.dtype
            ).reshape(())

        eps1 = update.new_tensor(float(group["eps"][1]))
        max_rel = float(group["max_relative_update"])
        param_for_cap = torch.where(torch.isfinite(param_rms), param_rms, eps1)
        cap = max_rel * torch.maximum(eps1, param_for_cap)
        ones = torch.ones((), device=update.device, dtype=update.dtype)
        safe_denom = torch.where(update_rms > 0, update_rms, ones)
        raw_scale = cap / safe_denom
        leave_unscaled = (~torch.isfinite(update_rms)) | (update_rms <= cap) | (update_rms == 0)
        scale = torch.where(leave_unscaled, ones, raw_scale)
        return update * scale, update_rms * scale

    def _update_beta1_from_dynamic_gain(self, group, global_mean_dynamic_gain: Optional[float]) -> None:
        """
        Update beta1 for a group based on global mean dynamic gain across all parameter groups.
        Scaling factor is normalized by number of groups to prevent excessive cumulative updates
        when multiple parameter groups are present.
        """
        # WIP: reserved for future use; currently not called.
        if global_mean_dynamic_gain is None:
            return
        limited = max(0.0, min(2.0, global_mean_dynamic_gain))
        delta = 0.01 * (limited - 1.0)
        group["beta1"] += delta
        group["beta1"] = max(0.1, min(0.99, group["beta1"]))

    @staticmethod
    def _get_options(param_group, param_shape):
        factored_setting = param_group.get("factored", None)
        if factored_setting is None:
            factored = len(param_shape) >= 2
        else:
            factored = factored_setting
        if factored and len(param_shape) < 2:
            factored = False
        # Enable first moment (exp_avg) if beta1 is set
        use_first_moment = param_group["beta1"] is not None and param_group["beta1"] != 0.0
        return factored, use_first_moment

    @staticmethod
    def _rms(tensor):
        return tensor.norm(2) / (tensor.numel() ** 0.5)

    @staticmethod
    def _finite_or_eps(tensor: torch.Tensor, eps: float, *, unsigned: bool = False) -> torch.Tensor:
        """Replace non-finite values with ±eps (or +eps if unsigned). Never writes 0."""
        eps = float(eps)
        return tensor.nan_to_num(nan=eps, posinf=eps, neginf=eps if unsigned else -eps)

    @staticmethod
    def _maybe_finite_or_eps_inplace(
        tensor: torch.Tensor, eps: float, *, unsigned: bool = False
    ) -> None:
        """In-place ``_finite_or_eps``."""
        eps = float(eps)
        tensor.nan_to_num_(nan=eps, posinf=eps, neginf=eps if unsigned else -eps)

    @staticmethod
    def _clamp_effective_wd(effective_wd):
        max_wd = 1.0 - 1e-6
        if isinstance(effective_wd, torch.Tensor):
            clamped = effective_wd.clamp(min=0.0, max=max_wd)
            return torch.where(
                torch.isfinite(effective_wd),
                clamped,
                torch.zeros_like(effective_wd),
            )
        if not math.isfinite(effective_wd):
            return 0.0
        return max(0.0, min(float(effective_wd), max_wd))

    @staticmethod
    def _reduce_python_scalars(values, weights, reduction, empty):
        """Weighted mean or max of Python floats. ``empty`` is returned when ``values`` is empty."""
        if not values:
            return empty
        if reduction == "max":
            return max(values)
        total = 0.0
        weight_sum = 0
        for value, weight in zip(values, weights):
            total += value * weight
            weight_sum += weight
        return total / (weight_sum + 1e-12)

    def _collect_keyed_state(self, params, state_key: str):
        """Split state values into Python floats or tensors. Mixed types are an error."""
        numbers = []
        tensors = []
        weights = []
        device = None
        saw_number = False
        saw_tensor = False
        for param in params:
            if param not in self.state or state_key not in self.state[param]:
                continue
            value = self.state[param][state_key]
            if isinstance(value, torch.Tensor):
                if saw_number:
                    raise TypeError(
                        f"state[{state_key!r}] mixes Python floats and tensors"
                    )
                saw_tensor = True
                value_tensor = torch.as_tensor(value, device=param.device, dtype=param.dtype)
                if device is None:
                    device = value_tensor.device
                tensors.append(value_tensor.to(device))
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if saw_tensor:
                    raise TypeError(
                        f"state[{state_key!r}] mixes Python floats and tensors"
                    )
                saw_number = True
                numbers.append(float(value))
            else:
                raise TypeError(
                    f"state[{state_key!r}] has unsupported type {type(value).__name__}"
                )
            weights.append(param.numel())
        return numbers, tensors, weights, device

    def _reduce_collected_state(self, numbers, tensors, weights, device, reduction, empty):
        if numbers:
            return self._reduce_python_scalars(numbers, weights, reduction, empty)
        if not tensors:
            return empty
        stacked = torch.stack(tensors)
        if reduction == "max":
            return stacked.max().item()
        weight_tensor = torch.tensor(weights, device=device, dtype=stacked.dtype)
        weighted_sum = torch.sum(stacked * weight_tensor)
        total_weight = torch.sum(weight_tensor)
        return (weighted_sum / (total_weight + 1e-12)).item()

    def _get_group_scalars(
        self,
        group,
        state_key,
        default=0.0,
        reduction='mean',
        params: Optional[Iterable[torch.nn.Parameter]] = None,
    ):
        """
        Collect per-parameter scalars from state for a group and return a float.
        Python floats are reduced on the host. Tensors keep the stacked device path.
        Only params that have state_key in state are included.
        If ``params`` is given, only those parameters are considered (same reduction pattern).
        Returns ``default`` when no parameters have ``state_key`` in state.
        """
        param_iter = group["params"] if params is None else params
        numbers, tensors, weights, device = self._collect_keyed_state(param_iter, state_key)
        return self._reduce_collected_state(
            numbers, tensors, weights, device, reduction, default
        )

    def _get_global_scalar(self, state_key: str) -> Optional[float]:
        """
        Weighted mean over all groups and parameters for a given scalar state_key.
        Weights are parameter sizes (p.numel()) to mirror _get_group_scalars behavior.
        """
        params = [param for group in self.param_groups for param in group["params"]]
        numbers, tensors, weights, device = self._collect_keyed_state(params, state_key)
        reduced = self._reduce_collected_state(
            numbers, tensors, weights, device, "mean", None
        )
        return reduced

    def _scalars_per_group_to_mean(self, per_group_list: List[float]) -> float:
        """Arithmetic mean over groups for get_mean_*."""
        if len(per_group_list) == 0:
            return 0.0
        return sum(per_group_list) / len(per_group_list)

    @staticmethod
    def _group_scalar_item(group, key: str, default: float = 0.0) -> float:
        t = group.get(key)
        if t is None:
            return default
        return t.item() if isinstance(t, torch.Tensor) else float(t)

    @staticmethod
    def _group_running_max_update(group, key: str, candidate: torch.Tensor) -> None:
        """In-place: group[key] = max(group[key], candidate), with device alignment."""
        candidate = candidate.detach()
        if key not in group:
            group[key] = candidate.clone()
            return
        current = group[key]
        if isinstance(current, torch.Tensor) and current.device != candidate.device:
            current = current.to(candidate.device)
            group[key] = current
        group[key] = torch.maximum(current, candidate)

    @staticmethod
    def _group_running_min_update(group, key: str, candidate: torch.Tensor) -> None:
        """In-place: group[key] = min(group[key], candidate), with device alignment."""
        candidate = candidate.detach()
        if key not in group:
            group[key] = candidate.clone()
            return
        current = group[key]
        if isinstance(current, torch.Tensor) and current.device != candidate.device:
            current = current.to(candidate.device)
            group[key] = current
        group[key] = torch.minimum(current, candidate)

    def _finalize_group_step_metrics(
        self,
        group,
        metrics: List[Tuple[torch.nn.Parameter, torch.Tensor, float]],
    ) -> None:
        """Aggregate Adafactor-specific per-param state and per-step rows into group scalars."""
        params_list = [p for p, _, _ in metrics if self.state.get(p) is not None]
        if not params_list:
            return

        ref_device = params_list[0].device
        ref_dtype = params_list[0].dtype
        total_numel = sum(p.numel() for p in params_list)

        avg_rms = self._get_group_scalars(
            group, "RMS", default=0.0, reduction='mean', params=params_list
        )

        sum_lr_weighted = sum(
            lr * p.numel() for p, _, lr in metrics if self.state.get(p) is not None
        )

        dr = float(group["rms_max_decay_rate"])
        if "rms_ema" not in group:
            group["rms_ema"] = torch.tensor(avg_rms, dtype=ref_dtype, device=ref_device)
        else:
            prev = self._group_scalar_item(group, "rms_ema", 0.0)
            group["rms_ema"] = torch.tensor(
                prev * dr + avg_rms * (1.0 - dr), dtype=ref_dtype, device=ref_device
            )
        group["lr_mean"] = torch.tensor(
            sum_lr_weighted / total_numel, dtype=ref_dtype, device=ref_device
        )

        for key in ("effective_lr", "effective_wd", "precond_gain", "momentum_gain", "beta2t"):
            val = self._get_group_scalars(
                group, key, default=0.0, reduction='mean', params=params_list
            )
            group[key] = torch.tensor(
                val, dtype=ref_dtype, device=ref_device
            )

    @staticmethod
    def _approx_sq_grad(exp_avg_sq_row, exp_avg_sq_col):
        # copy from fairseq's adafactor implementation:
        # https://github.com/huggingface/transformers/blob/8395f14de6068012787d83989c3627c3df6a252b/src/transformers/optimization.py#L505
        r_factor = (exp_avg_sq_row / exp_avg_sq_row.mean(dim=-
                    1, keepdim=True)).rsqrt_().unsqueeze(-1)
        c_factor = exp_avg_sq_col.unsqueeze(-2).rsqrt()
        return torch.mul(r_factor, c_factor)

    @staticmethod
    def _direction_sample_length(numel: int) -> int:
        """Coordinates kept for ``dir_consistency``. The whole vector when it is already small."""
        numel = int(numel)
        if numel <= Adafactor._DIRECTION_EMA_SAMPLE:
            return numel
        return Adafactor._DIRECTION_EMA_SAMPLE

    @staticmethod
    def _direction_sample_seed(group_index: int, param_index: int, numel: int) -> int:
        """Stable sample seed. Group order and shape only; not ``id`` or ``data_ptr``."""
        return (
            int(group_index) * 1_000_003 + int(param_index) * 1_009 + int(numel)
        ) & 0x7FFFFFFF

    def _direction_generator(self, device: torch.device) -> torch.Generator:
        generators = getattr(self, "_direction_generators", None)
        if generators is None:
            generators = {}
            self._direction_generators = generators
        key = str(device)
        generator = generators.get(key)
        if generator is None:
            generator = torch.Generator(device=device)
            generators[key] = generator
        return generator

    def _direction_indices(self, numel: int, device: torch.device, group_index: int, param_index: int):
        """Device-local sample coordinates, or ``None`` when the whole vector is used.

        Indices are drawn on ``device``. A CPU index must not index a CUDA update.
        """
        sample_len = self._direction_sample_length(numel)
        if numel <= sample_len:
            return None
        generator = self._direction_generator(device)
        generator.manual_seed(self._direction_sample_seed(group_index, param_index, numel))
        return torch.randint(0, numel, (sample_len,), device=device, generator=generator)

    def _direction_ema(self, state, sample_len: int, device: torch.device):
        """fp32 direction sketch. A different length is dropped, not cast in place."""
        buf = state.get("beta2_direction_ema")
        if (
            isinstance(buf, torch.Tensor)
            and buf.ndim == 1
            and buf.numel() == sample_len
            and buf.dtype == torch.float32
            and buf.device == device
        ):
            return buf
        if isinstance(buf, torch.Tensor) and buf.numel() == sample_len:
            buf = buf.detach().reshape(-1).to(device=device, dtype=torch.float32)
        else:
            buf = torch.zeros(sample_len, device=device, dtype=torch.float32)
        state["beta2_direction_ema"] = buf
        return buf

    def _migrate_direction_ema(self, state, param) -> None:
        """Drop a full-size checkpoint buffer. Keep a sketch and restore it to fp32."""
        expected = self._direction_sample_length(param.numel())
        buf = state.get("beta2_direction_ema")
        if not isinstance(buf, torch.Tensor) or buf.numel() != expected:
            state.pop("beta2_direction_ema", None)
            return
        if buf.ndim == 1 and buf.dtype == torch.float32 and buf.device == param.device:
            return
        state["beta2_direction_ema"] = buf.detach().reshape(-1).to(
            device=param.device, dtype=torch.float32
        )

    def step_hook(self):
        if not self.is_stochastic_rounding_accumulation:
            return
        # copy over stochastically rounded grads
        for group in self.param_groups:
            for param in group['params']:
                if param.requires_grad and hasattr(param, "_accum_grad"):
                    param.grad = param._accum_grad
                    del param._accum_grad

    def _commit_deferred_param_scalars(self, deferred: list) -> None:
        """Write per-parameter metric floats from one stacked host read."""
        if not deferred:
            return
        reference = deferred[0]["rms"]
        rows = []
        for row in deferred:
            weight_decay = row["effective_wd"]
            if weight_decay is None:
                weight_decay = reference.new_zeros(())
            rows.append(
                torch.stack(
                    (
                        row["rms"].reshape(()).to(device=reference.device, dtype=torch.float32),
                        row["grad_rms"].reshape(()).to(device=reference.device, dtype=torch.float32),
                        row["hat_rms"].reshape(()).to(device=reference.device, dtype=torch.float32),
                        row["signal_rms"].reshape(()).to(device=reference.device, dtype=torch.float32),
                        weight_decay.reshape(()).to(device=reference.device, dtype=torch.float32),
                    )
                )
            )
        host_rows = torch.stack(rows).detach().cpu().tolist()
        for row, values in zip(deferred, host_rows):
            rms_val = float(values[0])
            grad_rms = float(values[1])
            hat_rms = float(values[2])
            signal_rms = float(values[3])
            state = row["state"]
            eps0 = row["eps0"]
            lr = row["lr"]
            state["RMS"] = rms_val
            if grad_rms >= eps0:
                scaled_rms = hat_rms * lr
                state["precond_gain"] = hat_rms / (grad_rms + eps0)
                state["effective_lr"] = scaled_rms / (grad_rms + eps0)
                state["momentum_gain"] = scaled_rms / (signal_rms + eps0)
            else:
                state.pop("effective_lr", None)
                state.pop("precond_gain", None)
                state.pop("momentum_gain", None)
            if row["has_tensor_wd"]:
                state["effective_wd"] = float(values[4])

    # adafactor manages its own lr
    def get_learning_rates(self):
        """
        One value per group: mean LR over params in group (``lr_mean`` on the param group; 0 before first step).
        """
        out = []
        for group in self.param_groups:
            out.append(self._group_scalar_item(group, "lr_mean", 0.0))
        return out

    @torch.no_grad()
    def step(self, closure=None):
        """
        Performs a single optimization step

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        self.step_hook()
        loss = None
        if closure is not None:
            # Keep PyTorch closure contract compatibility under @torch.no_grad().
            with torch.enable_grad():
                loss = closure()

        self._global_lr()

        for group_index, group in enumerate(self.param_groups):
            decay_rate = group["rms_max_decay_rate"]
            if "rms_max" in group:
                group["rms_max"] = group["rms_max"] * decay_rate
            if "rms_min" in group:
                group["rms_min"] = group["rms_min"] / decay_rate

            metrics: List[Tuple[torch.nn.Parameter, torch.Tensor, float]] = []
            deferred: list = []

            for param_index, p in enumerate(group["params"]):
                if p.grad is None or not p.requires_grad:
                    continue

                grad = p.grad
                if grad.dtype != torch.float32:
                    grad = grad.to(torch.float32)
                if grad.is_sparse:
                    raise RuntimeError(
                        "Adafactor does not support sparse gradients.")
                eps0 = group["eps"][0]
                eps1 = group["eps"][1]
                grad = self._finite_or_eps(grad, eps0)
                
                # if p has atts _scale then it is quantized. We need to divide the grad by the scale
                # if hasattr(p, "_scale"):
                #     grad = grad / p._scale

                state = self.state[p]
                
                grad_shape = grad.shape

                factored, use_first_moment = self._get_options(
                    group, grad_shape)
                # State Initialization

                if len(state) == 0:
                    state["step"] = 0

                    if use_first_moment:
                        # Exponential moving average of gradient values
                        state["exp_avg"] = torch.zeros_like(grad)
                    if factored:
                        state["exp_avg_sq_row"] = torch.zeros(
                            grad_shape[:-1]).to(grad)
                        # For 2D tensors, grad_shape[:-2] is empty tuple, which is correct for column stats
                        state["exp_avg_sq_col"] = torch.zeros(
                            grad_shape[:-2] + grad_shape[-1:]).to(grad)
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(grad)

                else:
                    if use_first_moment:
                        if "exp_avg" not in state:
                            state["exp_avg"] = torch.zeros_like(grad)
                        else:
                            state["exp_avg"] = state["exp_avg"].to(grad)

                    self._ensure_second_moment_state(
                        state, factored, grad_shape, grad
                    )

                state["step"] += 1
                beta2t = 1.0 - math.pow(state["step"], group["decay_rate"])
                state["beta2t"] = float(beta2t)

                p_data_fp32 = p
                is_quantized = isinstance(p_data_fp32, QBytesTensor)
                
                if is_quantized:
                    p_data_fp32 = p_data_fp32.dequantize()
                if p.dtype != torch.float32:
                    p_data_fp32 = p_data_fp32.float()

                self._maybe_finite_or_eps_inplace(p_data_fp32, eps1)
                rms_t = self._rms(p_data_fp32)
                self._group_running_max_update(group, "rms_max", rms_t)
                self._group_running_min_update(group, "rms_min", rms_t)

                state["grad_rms"] = self._rms(grad)
                gr = state["grad_rms"]

                update = (grad**2) + eps0
                if factored:
                    exp_avg_sq_row = state["exp_avg_sq_row"]
                    exp_avg_sq_col = state["exp_avg_sq_col"]

                    exp_avg_sq_row.mul_(beta2t).add_(
                        update.mean(dim=-1), alpha=(1.0 - beta2t))
                    exp_avg_sq_col.mul_(beta2t).add_(
                        update.mean(dim=-2), alpha=(1.0 - beta2t))
                    self._maybe_finite_or_eps_inplace(exp_avg_sq_row, eps0, unsigned=True)
                    self._maybe_finite_or_eps_inplace(exp_avg_sq_col, eps0, unsigned=True)

                    # Approximation of exponential moving average of square of gradient
                    update = self._approx_sq_grad(
                        exp_avg_sq_row, exp_avg_sq_col)
                    update.mul_(grad)
                else:
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg_sq.mul_(beta2t).add_(update, alpha=(1.0 - beta2t))
                    self._maybe_finite_or_eps_inplace(exp_avg_sq, eps0, unsigned=True)
                    update = exp_avg_sq.clamp(min=eps0).rsqrt().mul_(grad)

                # Preconditioned + clipped direction (before LR) for metrics
                update_hat = update.div_(
                    (self._rms(update) / group["clip_threshold"]).clamp_(min=1.0))
                self._maybe_finite_or_eps_inplace(update_hat, eps0)

                # Directional consistency on a fixed coordinate sample. The sketch
                # is a metric only; the weight update does not read it.
                flat = update_hat.reshape(-1)
                if not flat.is_contiguous():
                    flat = flat.contiguous()
                indices = self._direction_indices(
                    flat.numel(), flat.device, group_index, param_index
                )
                sample = flat if indices is None else flat.index_select(0, indices)
                direction_ema = self._direction_ema(state, sample.numel(), sample.device)
                state["dir_consistency"] = torch.nn.functional.cosine_similarity(
                    sample, direction_ema, dim=0, eps=1e-8
                )
                direction_ema.mul_(beta2t).add_(sample, alpha=(1.0 - beta2t))

                lr = self._get_lr(group)
                scaled_update = update_hat.mul(lr)
                current_update_sq = scaled_update.pow(2).mean()
                if "beta2_update_sq_ema" in state:
                    signal_sq = torch.as_tensor(
                        state["beta2_update_sq_ema"],
                        device=grad.device,
                        dtype=grad.dtype,
                    ).reshape(())
                else:
                    signal_sq = current_update_sq.detach()
                state["beta2_update_sq_ema"] = (
                    signal_sq * beta2t + current_update_sq.detach() * (1.0 - beta2t)
                ).to(dtype=p.dtype)

                if use_first_moment:
                    exp_avg = state["exp_avg"]

                    # Use beta1 if available
                    beta1_for_ema = group["beta1"]

                    # Momentum on clipped+lr-scaled direction (transformers / pre-16acf685)
                    exp_avg.mul_(beta1_for_ema).add_(scaled_update, alpha=(1 - beta1_for_ema))
                    self._maybe_finite_or_eps_inplace(exp_avg, eps0)

                    update = exp_avg

                else:
                    self._maybe_finite_or_eps_inplace(scaled_update, eps0)
                    update = scaled_update

                update_rms = self._rms(update)
                update, update_rms = self._cap_relative_update(
                    update, update_rms, rms_t, group
                )
                hat_rms_t = self._rms(update_hat).detach()
                signal_rms_t = torch.sqrt(signal_sq.detach() + 1e-12)

                has_tensor_wd = False
                wd_tensor = None
                if group["weight_decay"] != 0 and not group.get("is_magnitude", False):
                    wd = group["weight_decay"]
                    weight_decay_mode = self._validate_weight_decay_mode(
                        group.get("weight_decay_mode", "absolute")
                    )
                    if weight_decay_mode == "update_rms":
                        # Intentionally no `lr` here: this mode is RMS-conditioned shrinkage by design.
                        # With typical defaults (lr=1e-4, update_rms~5e-5..1e-4, weight_decay=1e-4),
                        # multiplier (1 - wd * update_rms) stays ~0.99999999 and cannot flip sign.
                        effective_wd = self._clamp_effective_wd(wd * update_rms)
                        p_data_fp32.mul_(1.0 - effective_wd)
                    elif weight_decay_mode == "param_rms":
                        # Intentionally no `lr` here: this mode is RMS-conditioned shrinkage by design.
                        # For param_rms mode under the same defaults and RMS~1, (1 - wd * rms) ~= 0.9999 (>0).
                        effective_wd = self._clamp_effective_wd(wd * rms_t)
                        p_data_fp32.mul_(1.0 - effective_wd)
                    elif weight_decay_mode == "constant":
                        effective_wd = self._clamp_effective_wd(wd)
                        p_data_fp32.mul_(1.0 - effective_wd)
                    else:
                        # Absolute WD uses pre-Gaussian LR so index weighting affects
                        # updates only, not weight decay (equal WD across indexes).
                        # Parameter RMS does not scale this learning rate.
                        wd_lr = self._get_lr(group, apply_index_scale=False)
                        effective_wd = self._clamp_effective_wd(wd * wd_lr)
                        p_data_fp32.mul_(1.0 - effective_wd)
                    if isinstance(effective_wd, torch.Tensor):
                        has_tensor_wd = True
                        wd_tensor = effective_wd.detach()
                    else:
                        state["effective_wd"] = float(effective_wd)
                else:
                    state.pop("effective_wd", None)

                p_data_fp32.add_(-update)

                if p.dtype != torch.float32 or is_quantized:
                    use_stochastic = (
                        self.stochastic_rounding
                        and p.device.type != "cpu"
                        and p_data_fp32.device.type != "cpu"
                    )
                    if use_stochastic:
                        copy_stochastic(p, p_data_fp32)
                    else:
                        update_parameter(p, p_data_fp32)

                metrics.append(
                    (
                        p,
                        update_rms.detach(),
                        float(lr),
                    )
                )
                deferred.append(
                    {
                        "state": state,
                        "rms": rms_t.detach(),
                        "grad_rms": gr.detach(),
                        "hat_rms": hat_rms_t,
                        "signal_rms": signal_rms_t,
                        "effective_wd": wd_tensor,
                        "has_tensor_wd": has_tensor_wd,
                        "eps0": float(eps0),
                        "lr": float(lr),
                    }
                )

            self._commit_deferred_param_scalars(deferred)
            increment = group.get("weight_decay_increment", 0.0)
            if increment is None:
                increment = 0.0
            group["weight_decay"] = max(
                0.0,
                min(1.0, group.get("weight_decay", 0.0) + increment),
            )
            self._finalize_group_step_metrics(group, metrics)

        return loss
        
    def get_mean_learning_rate(self):
        """Mean learning rate across groups (unified tensor reduction)."""
        return self._scalars_per_group_to_mean(self.get_learning_rates())

    def get_weight_decay(self):
        """Mean weight_decay across groups (unified tensor reduction)."""
        per_group = [float(group.get("weight_decay", 0.0)) for group in self.param_groups]
        return self._scalars_per_group_to_mean(per_group)

    def get_effective_lr(self):
        """
        Weighted mean of per-param ``scaled_update_rms / grad_rms`` per group (beta2 trajectory).
        """
        out = []
        for group in self.param_groups:
            out.append(self._group_scalar_item(group, "effective_lr", 0.0))
        return out

    def get_mean_effective_lr(self):
        """Mean effective_lr across all parameter groups."""
        return self._scalars_per_group_to_mean(self.get_effective_lr())

    def get_effective_wd(self):
        """
        Weighted mean of per-param effective weight decay per group (the scalar in ``p *= (1 - effective_wd)``).
        """
        out = []
        for group in self.param_groups:
            out.append(self._group_scalar_item(group, "effective_wd", 0.0))
        return out

    def get_mean_effective_wd(self):
        """Mean effective_wd across all parameter groups."""
        return self._scalars_per_group_to_mean(self.get_effective_wd())

    def get_precond_gain(self):
        """
        Weighted mean of per-param ``update_hat_rms / grad_rms`` per group (preconditioner + clip).
        """
        out = []
        for group in self.param_groups:
            out.append(self._group_scalar_item(group, "precond_gain", 0.0))
        return out

    def get_mean_precond_gain(self):
        """Mean precond_gain across all parameter groups."""
        return self._scalars_per_group_to_mean(self.get_precond_gain())

    def get_momentum_gain(self):
        """
        Weighted mean of per-param ``scaled_update_rms / beta2_signal_rms`` per group.
        Kept under the historical metric name for backward compatibility.
        """
        out = []
        for group in self.param_groups:
            out.append(self._group_scalar_item(group, "momentum_gain", 0.0))
        return out

    def get_mean_momentum_gain(self):
        """Mean momentum_gain across all parameter groups."""
        return self._scalars_per_group_to_mean(self.get_momentum_gain())

    def get_dir_consistency(self):
        """Get Directional Consistency (cosine similarity to beta2 direction EMA) per group."""
        out = []
        for group in self.param_groups:
            v = self._get_group_scalars(group, "dir_consistency", default=0.0, reduction='mean')
            out.append(v)
        return out

    def get_mean_dir_consistency(self):
        """Mean Directional Consistency across all parameter groups."""
        return self._scalars_per_group_to_mean(self.get_dir_consistency())

    def get_beta1(self):
        """Get beta1 (momentum coefficient) for each parameter group (legacy metric)."""
        out = []
        for group in self.param_groups:
            beta1 = group.get("beta1", 0.0)
            out.append(beta1 if beta1 is not None else 0.0)
        return out

    def get_mean_beta1(self):
        """Mean beta1 (momentum coefficient) across all parameter groups (legacy metric)."""
        return self._scalars_per_group_to_mean(self.get_beta1())

    def get_beta2(self):
        """Applied ``beta2t`` for each parameter group (0 before the first step)."""
        out = []
        for group in self.param_groups:
            out.append(self._group_scalar_item(group, "beta2t", 0.0))
        return out

    def get_mean_beta2(self):
        """Mean applied ``beta2t`` across all parameter groups."""
        return self._scalars_per_group_to_mean(self.get_beta2())
