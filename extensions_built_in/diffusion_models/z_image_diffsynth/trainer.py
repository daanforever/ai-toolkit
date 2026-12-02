# ZImageDiffSynthTrainer: DiffusionTrainer for arch zimage_diffsynth (DiffSynth DiT/forward).

import math
import os
import sqlite3

import torch

from toolkit.extension import Extension
from toolkit.lora_special import lora_effective_alpha, lora_scale
from toolkit.print import print_acc
from extensions_built_in.sd_trainer.DiffusionTrainer import DiffusionTrainer
from extensions_built_in.sd_trainer.SDTrainer import batch_num_samples
from .turbo_lora import format_turbo_lora_weight, run_imitation_pass
from .model import _disable_network_merge_in
from .stable_lora import (
    STABLE_LORA_STATE_FILENAME,
    apply_shrink,
    format_restore_ignored_log,
    format_restored_log,
    format_setup_log,
    format_stable_log,
    restore_stable_state,
    save_stable_state,
    setup_stable_lora,
    should_check,
    shrink_percent_from_configs,
)
from .util_ui.queue import drain_runtime_commands


def _read_use_diffsynth_training_loop_from_config(config) -> bool:
    use_diffsynth_training_loop = True
    if isinstance(config, dict):
        try:
            model_cfg = config.get("model", {}) or {}
            model_kwargs = model_cfg.get("model_kwargs", {}) or {}
            use_diffsynth_training_loop = model_kwargs.get(
                "use_diffsynth_training_loop", True
            )
        except Exception:
            use_diffsynth_training_loop = True
    return bool(use_diffsynth_training_loop)


def _read_use_dynamic_shifting_from_config(config) -> bool:
    if isinstance(config, dict):
        try:
            model_cfg = config.get("model", {}) or {}
            model_kwargs = model_cfg.get("model_kwargs", {}) or {}
            return bool(model_kwargs.get("use_dynamic_shifting", False))
        except Exception:
            return False
    return False


def _model_kwargs_from_config(config) -> dict:
    if isinstance(config, dict):
        try:
            model_cfg = config.get("model", {}) or {}
            return dict(model_cfg.get("model_kwargs", {}) or {})
        except Exception:
            return {}
    return {}


def _write_model_kwarg(trainer, config, key: str, value) -> None:
    """Persist a model_kwargs entry on both live model_config and raw config dict."""
    try:
        mk = dict(getattr(trainer.model_config, "model_kwargs", None) or {})
        mk[key] = value
        trainer.model_config.model_kwargs = mk
    except Exception:
        pass
    if isinstance(config, dict):
        try:
            model_cfg = config.setdefault("model", {})
            model_kwargs = model_cfg.setdefault("model_kwargs", {})
            model_kwargs[key] = value
        except Exception:
            pass


def _runtime_linear_alpha_int(value) -> int:
    """Cast a stored linear_alpha to int. Fractional values raise ValueError.

    ``int(8.5)`` would truncate, so a float is accepted only when it is a
    finite whole number. Non-positive integers pass through; the apply step
    rejects them after every rank has read the row.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"runtime linear_alpha must be a finite number > 0, got {value!r}"
        )
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(
                f"runtime linear_alpha must be a finite number > 0, got {value!r}"
            )
        return int(value)
    return value


class ZImageDiffSynthTrainer(DiffusionTrainer):
    """
    Trainer for Z-Image DiffSynth (arch zimage_diffsynth).

    It keeps the generic DiffusionTrainer loop, but hard-wires the parts of
    train_config that should match the original DiffSynth Z-Image training:
    - flow-matching noise scheduler
    - MSE loss on rectified-flow target
    - linear timesteps (used together with DiffSynth-style training weights)
    """

    def __init__(self, process_id, job, config, **kwargs):
        # Let DiffusionTrainer / SDTrainer do their normal initialization first.
        super().__init__(process_id, job, config, **kwargs)

        model_config = getattr(self, "model_config", None)
        if model_config is not None and getattr(model_config, "compile", False) is True:
            raise ValueError(
                "zimage_diffsynth does not support model.compile; set model.compile: false."
            )

        tc = self.train_config

        cfg = getattr(self, "config", None)
        use_diffsynth_training_loop = _read_use_diffsynth_training_loop_from_config(cfg)
        use_dynamic_shifting = _read_use_dynamic_shifting_from_config(cfg)

        if getattr(tc, "timestep_type", None) == "turbo_prior":
            mk = _model_kwargs_from_config(cfg)
            try:
                mk_live = dict(getattr(self.model_config, "model_kwargs", None) or {})
                mk = {**mk, **mk_live}
            except Exception:
                pass

            if "use_diffsynth_prompt_encoding" in mk:
                if not bool(mk["use_diffsynth_prompt_encoding"]):
                    raise ValueError(
                        "timestep_type=turbo_prior requires use_diffsynth_prompt_encoding=true "
                        "(explicit false is not allowed)."
                    )
            else:
                _write_model_kwarg(self, cfg, "use_diffsynth_prompt_encoding", True)

            if use_diffsynth_training_loop:
                raise ValueError(
                    "timestep_type=turbo_prior requires use_diffsynth_training_loop=false "
                    "(toolkit TimestepSampler); true is not allowed."
                )

            if getattr(tc, "content_or_style", None) in (
                "gaussian",
                "gaussian_bimodal",
            ):
                raise ValueError(
                    "timestep_type=turbo_prior is incompatible with content_or_style="
                    f"{tc.content_or_style!r}; use balanced (or another non-gaussian mode)."
                )

            if use_dynamic_shifting:
                raise ValueError(
                    "timestep_type=turbo_prior requires use_dynamic_shifting=false "
                    "(official Turbo uses static shift); true is not allowed."
                )

        turbo_teacher = bool(getattr(tc, "turbo_teacher_weight", False))
        if turbo_teacher:
            if getattr(tc, "timestep_type", None) != "turbo_prior":
                raise ValueError(
                    "turbo_teacher_weight=true requires train.timestep_type=turbo_prior "
                    f"(got {getattr(tc, 'timestep_type', None)!r})."
                )
            if use_diffsynth_training_loop:
                raise ValueError(
                    "turbo_teacher_weight=true requires use_diffsynth_training_loop=false "
                    "(toolkit path); DiffSynth training loop is not allowed."
                )
            sampling_path = getattr(self.model_config, "sampling_name_or_path", None)
            if not sampling_path:
                raise ValueError(
                    "turbo_teacher_weight=true requires model.sampling_name_or_path "
                    "(Z-Image-Turbo / _sampling_transformer)."
                )

        if getattr(tc, "turbo_lora", False) is True:
            opt = getattr(tc, "optimizer", None)
            if not isinstance(opt, str) or opt.lower() != "adafactor":
                raise ValueError(
                    "turbo_lora=true requires train.optimizer='adafactor' "
                    f"(got {opt!r})."
                )
            sampling_path = getattr(self.model_config, "sampling_name_or_path", None)
            if not sampling_path:
                raise ValueError(
                    "turbo_lora=true requires model.sampling_name_or_path "
                    "(Z-Image-Turbo / _sampling_transformer)."
                )
            if getattr(tc, "turbo_teacher_weight", False) is True:
                raise ValueError(
                    "turbo_lora=true is incompatible with train.turbo_teacher_weight=true."
                )
            if getattr(tc, "cache_text_embeddings", False) is not True:
                raise ValueError(
                    "turbo_lora=true requires train.cache_text_embeddings=true."
                )

        self.use_diffsynth_training_loop = use_diffsynth_training_loop
        self._requested_use_dynamic_shifting = use_dynamic_shifting
        self.use_dynamic_shifting = use_dynamic_shifting
        # Set in _aggregate_flow_matching_mse_loss when DiffSynth weighting is already applied.
        self._skip_post_timestep_weighting_once = False

        # Always train Z-Image in flow-matching mode with 1000 train timesteps.
        # We let ZImageDiffSynthModel.get_train_scheduler() provide the actual
        # DiffSynth-compatible scheduler via BaseSDTrainProcess when
        # train_config.noise_scheduler is None.
        tc.noise_scheduler = None
        tc.num_train_timesteps = getattr(tc, "num_train_timesteps", 1000) or 1000

        if use_diffsynth_training_loop:
            self.print("ZImage DiffSynth: using DiffSynth training loop (linear timesteps, MSE, no SNR reweighting).")
            # Use MSE loss on rectified-flow target (noise - latents) as in DiffSynth.
            tc.loss_type = "mse"

            # Let our FlowMatch scheduler control weighting; keep timesteps linear.
            tc.timestep_type = "linear"
            # True: keeps train_config aligned with DiffSynth-style timestep weights (same family as
            # Z-Image.sh / FlowMatchSFTLoss). In the usual MSE path, weights are applied inside
            # ZImageDiffSynthTrainer._aggregate_flow_matching_mse_loss → aggregate_flow_matching_mse_diffsynth
            # (get_weights_for_timesteps, then multiply per batch after spatial mean)—not only via SDTrainer._apply.
            # If we fall back to super()._aggregate_flow_matching_mse_loss (e.g. do_prior_divergence), SDTrainer
            # uses _apply_flow_timestep_element_weights, which also keys off linear_timesteps for flow matching.
            tc.linear_timesteps = True
            tc.linear_timesteps2 = False

            # Disable SNR re-weighting — DiffSynth already applies its own weighting.
            tc.snr_gamma = None
            tc.min_snr_gamma = None
        else:
            self.print("ZImage DiffSynth: not using DiffSynth training loop (respecting train_config: timestep_type, content_or_style, SNR).")
            # In toolkit-loop mode, the shared BatchProcessor chooses how it prepares
            # the training timestep tensor based on `train_config.noise_scheduler`
            # string. Without overriding the default `None`, it would fall back to
            # the inference-style `set_timesteps()` path and produce a different
            # timestep grid than `TimestepSampler`/gaussian weights expect.
            tc.noise_scheduler = "flowmatch"
        self._refresh_dynamic_shifting_runtime(log_transitions=True)

    def _set_use_dynamic_shifting_state(self, enabled: bool):
        enabled = bool(enabled)
        self.use_dynamic_shifting = enabled

        try:
            mk = dict(getattr(self.model_config, "model_kwargs", None) or {})
            mk["use_dynamic_shifting"] = enabled
            self.model_config.model_kwargs = mk
        except Exception:
            pass

        cfg = getattr(self, "config", None)
        if isinstance(cfg, dict):
            try:
                model_cfg = cfg.setdefault("model", {})
                model_kwargs = model_cfg.setdefault("model_kwargs", {})
                model_kwargs["use_dynamic_shifting"] = enabled
            except Exception:
                pass

        sd = getattr(self, "sd", None)
        scheduler = getattr(sd, "noise_scheduler", None)
        if scheduler is None:
            return
        try:
            if hasattr(scheduler, "config"):
                scheduler.config.use_dynamic_shifting = enabled
        except Exception:
            pass
        try:
            if hasattr(scheduler, "use_dynamic_shifting"):
                scheduler.use_dynamic_shifting = enabled
        except Exception:
            pass

    def _refresh_dynamic_shifting_runtime(self, *, log_transitions: bool = False):
        requested = bool(getattr(self, "_requested_use_dynamic_shifting", False))
        timestep_type = getattr(self.train_config, "timestep_type", None)
        allow_dynamic_shifting = (
            (not self.use_diffsynth_training_loop)
            and timestep_type in ("shift", "flux_shift")
        )
        should_enable = requested and allow_dynamic_shifting
        previous = bool(getattr(self, "use_dynamic_shifting", False))

        if previous != should_enable:
            self._set_use_dynamic_shifting_state(should_enable)
            if requested:
                if should_enable:
                    print_acc(
                        "ZImage DiffSynth: enabling use_dynamic_shifting for training and sampling "
                        f"(use_diffsynth_training_loop={self.use_diffsynth_training_loop}, "
                        f"train.timestep_type={timestep_type!r})."
                    )
                else:
                    print_acc(
                        "ZImage DiffSynth: ignoring use_dynamic_shifting for both training and sampling "
                        f"(use_diffsynth_training_loop={self.use_diffsynth_training_loop}, "
                        f"train.timestep_type={timestep_type!r}; requires 'shift' or 'flux_shift')."
                    )
            return

        if log_transitions and requested and not should_enable:
            print_acc(
                "ZImage DiffSynth: ignoring use_dynamic_shifting for both training and sampling "
                f"(use_diffsynth_training_loop={self.use_diffsynth_training_loop}, "
                f"train.timestep_type={timestep_type!r}; requires 'shift' or 'flux_shift')."
            )

    def apply_runtime_timestep_type(self):
        super().apply_runtime_timestep_type()
        self._refresh_dynamic_shifting_runtime()

    def apply_runtime_turbo_teacher_mode(self, enabled: bool) -> None:
        """Flip train.turbo_teacher_weight and pin DiT residency at runtime."""
        enabled = bool(enabled)
        if enabled:
            if getattr(self.train_config, "timestep_type", None) != "turbo_prior":
                raise ValueError(
                    "turbo_teacher_weight=true requires train.timestep_type=turbo_prior "
                    f"(got {getattr(self.train_config, 'timestep_type', None)!r})."
                )
            if getattr(self, "use_diffsynth_training_loop", False):
                raise ValueError(
                    "turbo_teacher_weight=true requires use_diffsynth_training_loop=false "
                    "(toolkit path); DiffSynth training loop is not allowed."
                )
            sampling_path = getattr(self.model_config, "sampling_name_or_path", None)
            if not sampling_path:
                raise ValueError(
                    "turbo_teacher_weight=true requires model.sampling_name_or_path "
                    "(Z-Image-Turbo / _sampling_transformer)."
                )
            sd = getattr(self, "sd", None)
            if sd is not None and getattr(sd, "_sampling_transformer", None) is None:
                raise ValueError(
                    "turbo_teacher_weight=true requires a loaded sampling transformer "
                    "(set model.sampling_name_or_path to Z-Image-Turbo)."
                )
        sd = getattr(self, "sd", None)
        if sd is not None:
            sd.apply_turbo_teacher_mode(enabled)
            self.network = sd.network
        self.train_config.turbo_teacher_weight = enabled

    def hook_train_loop(self, batch):
        """Concept loop, then one imitation backward per microbatch when enabled."""
        turbo_lora = getattr(self.train_config, "turbo_lora", False) is True
        if turbo_lora:
            if not getattr(self, "_turbo_lora_announced", False):
                weight = format_turbo_lora_weight(self.train_config.turbo_lora_weight)
                slots = self.train_config.turbo_prior_steps
                print_acc(
                    f"[zimage_diffsynth] turbo_lora=true weight={weight} slots={slots}"
                )
                self._turbo_lora_announced = True
            self._turbo_lora_mse_terms = []
        loss_dict = super().hook_train_loop(batch)
        if turbo_lora:
            total = 0.0
            weighted = 0.0
            for mse, n_samples in self._turbo_lora_mse_terms:
                weighted += mse * n_samples
                total += n_samples
            loss_dict["turbo_lora"] = weighted / total
        return loss_dict

    def _after_train_single_accumulation(self, batch, microbatch_scale: float) -> None:
        if getattr(self.train_config, "turbo_lora", False) is not True:
            return
        residual_mse = run_imitation_pass(self, batch, microbatch_scale)
        self._turbo_lora_mse_terms.append(
            (float(residual_mse.detach()), batch_num_samples(batch))
        )

    def hook_before_optimizer_step(self):
        """Shrink LoRA A when ``stable_lora_shrink`` is not 0. See ``stable_lora.py``."""
        super().hook_before_optimizer_step()
        percent = shrink_percent_from_configs(
            getattr(self, "network_config", None),
            getattr(getattr(self, "network", None), "network_config", None),
        )
        if percent == 0.0:
            return
        network = getattr(self, "network", None)
        if network is None:
            return
        if getattr(self, "_stable_lora_network_id", None) != id(network):
            self._build_stable_lora_setup(network, percent)
        setup = self._stable_lora_setup
        if setup.skip_reason is not None:
            return
        self._stable_lora_step += 1
        newly = apply_shrink(
            setup.pairs,
            percent,
            check=should_check(self._stable_lora_step),
        )
        if newly:
            stable = sum(1 for pair in setup.pairs if pair.stable)
            print_acc(format_stable_log(stable, len(setup.pairs)))

    def _runtime_rank_barrier(self) -> None:
        """Block until every rank reaches this point. No-op without a process group."""
        accelerator = getattr(self, "accelerator", None)
        if accelerator is None:
            return
        wait = getattr(accelerator, "wait_for_everyone", None)
        if wait is None:
            return
        wait()

    def _read_runtime_linear_alpha(self):
        """Read RuntimeParams.runtime_linear_alpha. Missing table or column is absent."""
        try:
            return self._get_runtime_scalar(
                "runtime_linear_alpha", _runtime_linear_alpha_int
            )
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if "no such column" in message or "no such table" in message:
                return None
            raise

    def _unwrap_lora_network(self, network):
        """Peel DDP and compile wrappers until the LoRA network is visible."""
        current = network
        for _ in range(4):
            if getattr(current, "network_type", None) is not None or hasattr(current, "unet_loras"):
                return current
            inner = getattr(current, "_orig_mod", None)
            if inner is None:
                inner = getattr(current, "module", None)
            if inner is None or inner is current:
                return current
            current = inner
        return current

    def _linear_alpha_networks(self):
        """Live LoRA networks, unwrapped and deduped.

        Training swaps ``self.network`` with the sampling network. ``scale`` is
        not shared across that pair, so each object has to be updated.
        """
        sd = getattr(self, "sd", None)
        candidates = [getattr(self, "network", None)]
        if sd is not None:
            candidates.extend(
                (
                    getattr(sd, "network", None),
                    getattr(sd, "_sampling_network", None),
                    getattr(sd, "_saved_train_network", None),
                )
            )
        networks = []
        seen = set()
        for network in candidates:
            if network is None:
                continue
            network = self._unwrap_lora_network(network)
            if network is None:
                continue
            key = id(network)
            if key in seen:
                continue
            seen.add(key)
            networks.append(network)
        return networks

    def _set_lora_linear_alpha(self, value: float) -> None:
        """Set alpha and scale on every live LoRA module. A and B stay put."""
        networks = self._linear_alpha_networks()
        if not networks:
            raise ValueError("runtime linear_alpha: no network")
        for network in networks:
            network_type = getattr(network, "network_type", None)
            if network_type != "lora":
                raise ValueError(
                    "runtime linear_alpha requires network.type lora, "
                    f"got {network_type!r}"
                )
            modules = getattr(network, "unet_loras", None)
            if not modules:
                raise ValueError("runtime linear_alpha: network has no unet_loras")
        for network in networks:
            for module in network.unet_loras:
                use_rslora = bool(getattr(module, "use_rslora", False))
                module.scale = lora_scale(value, module.lora_dim, use_rslora)
                module.alpha.fill_(
                    lora_effective_alpha(value, module.lora_dim, use_rslora)
                )
            network.alpha = value

    def _linear_alpha_matches(self, value: int) -> bool:
        """True when every live LoRA network already has this alpha and scale.

        The alpha buffer stores the effective alpha (``scale * rank``), which
        equals ``value`` only when rsLoRA is off.
        """
        networks = self._linear_alpha_networks()
        if not networks:
            return False
        for network in networks:
            if getattr(network, "network_type", None) != "lora":
                return False
            if getattr(network, "alpha", None) != value:
                return False
            modules = getattr(network, "unet_loras", None)
            if not modules:
                return False
            for module in modules:
                use_rslora = bool(getattr(module, "use_rslora", False))
                if module.scale != lora_scale(value, module.lora_dim, use_rslora):
                    return False
                expected = lora_effective_alpha(value, module.lora_dim, use_rslora)
                stored = torch.empty((), dtype=module.alpha.dtype, device=module.alpha.device)
                stored.fill_(expected)
                if not torch.equal(module.alpha.reshape(()), stored):
                    return False
        return True

    def apply_runtime_linear_alpha(self) -> None:
        """Apply RuntimeParams.runtime_linear_alpha, then clear the column.

        Every rank reads the row before the barrier. Rank 0 clears only after
        that, so another rank cannot observe NULL and skip the update.
        A value that already matches every live network is not set again and
        is not logged. The column is still cleared.
        """
        if not self.is_ui_trainer:
            return
        read_error = None
        value = None
        try:
            value = self._read_runtime_linear_alpha()
        except ValueError as exc:
            read_error = exc
        self._runtime_rank_barrier()
        if read_error is not None:
            raise read_error
        if value is None:
            return
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(
                f"runtime linear_alpha must be a finite number > 0, got {value!r}"
            )
        if not self._linear_alpha_matches(value):
            self._set_lora_linear_alpha(value)
            print_acc(f"\nruntime linear_alpha from UI/DB: {value}")
        self._clear_runtime_columns("runtime_linear_alpha")

    def _reapply_config_linear_alpha(self) -> None:
        """Put config linear_alpha back onto modules after a checkpoint load.

        ``load_state_dict`` restores the alpha buffer and leaves ``scale`` at
        the value from network init. Config wins when it is a positive finite
        alpha. Zero stays untouched: module init treats 0 as rank.
        """
        raw_network = getattr(self, "network", None)
        if raw_network is None:
            return
        network = self._unwrap_lora_network(raw_network)
        if getattr(network, "network_type", None) != "lora":
            return
        config = getattr(self, "network_config", None)
        if config is None:
            return
        raw = getattr(config, "linear_alpha", None)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return
        value = float(raw)
        if not math.isfinite(value) or value <= 0:
            return
        self._set_lora_linear_alpha(value)

    def load_weights(self, path):
        super().load_weights(path)
        self._reapply_config_linear_alpha()

    def end_step_hook(self):
        """Apply queued util-ui commands after the other runtime updates."""
        super().end_step_hook()
        self.apply_runtime_linear_alpha()
        drain_runtime_commands(self)

    def _build_stable_lora_setup(self, network, percent: float) -> None:
        """Build pairs for ``network``. Restore flags only on the first setup."""
        restore = not hasattr(self, "_stable_lora_setup")
        setup = setup_stable_lora(network)
        self._stable_lora_network_id = id(network)
        self._stable_lora_setup = setup
        self._stable_lora_step = 0
        print_acc(format_setup_log(percent, setup))
        if restore:
            self._restore_stable_lora_flags(network, setup)

    def _restore_stable_lora_flags(self, network, setup) -> None:
        """Apply ``stable_lora.pt`` before the step-1 check. Later rebuilds skip this."""
        if setup.skip_reason is not None or not setup.pairs:
            return
        if getattr(network, "did_change_weights", False):
            print_acc(format_restore_ignored_log("weights changed"))
            return
        path = os.path.join(self.save_root, STABLE_LORA_STATE_FILENAME)
        if not os.path.exists(path):
            return
        loaded = restore_stable_state(path, setup.pairs)
        if loaded.applied:
            print_acc(format_restored_log(loaded.stable_count, len(setup.pairs)))
            return
        print_acc(
            format_restore_ignored_log(
                f"pair count {loaded.saved_length} != {len(setup.pairs)}"
            )
        )

    def post_save_hook(self, save_path):
        """Write stable flags beside ``optimizer.pt``. Runs after the base save."""
        super().post_save_hook(save_path)
        setup = getattr(self, "_stable_lora_setup", None)
        if setup is None or setup.skip_reason is not None or not setup.pairs:
            return
        save_stable_state(
            os.path.join(self.save_root, STABLE_LORA_STATE_FILENAME),
            setup.pairs,
        )

    def hook_before_train_loop(self):
        """
        Run SDTrainer.setup (including optional text-encoder unload), then place main vs sampling
        transformers before baseline sampling / ``set_device_state`` at loop start.
        """
        sd = getattr(self, "sd", None)
        # Canonical turbo intent for text-cache exit restore. Do NOT call
        # apply_turbo_teacher_mode yet: that remounts sampling DiT while the real TE
        # is still on CUDA (~8GB + ~6GB peak). Exit reads ``_train_on_turbo``.
        # Always assign bool so a False path clears any stale True intent.
        if sd is not None:
            sd._train_on_turbo = bool(
                getattr(self.train_config, "turbo_teacher_weight", False)
            )
        super(DiffusionTrainer, self).hook_before_train_loop()
        sd = getattr(self, "sd", None)
        if sd is not None:
            # Exclusive pin only: do not _move_main_network before apply (co-resides
            # with Turbo when turbo_teacher_weight=true; CPU no-op cannot undo).
            sd.apply_turbo_teacher_mode(
                bool(getattr(self.train_config, "turbo_teacher_weight", False))
            )
            self.network = sd.network
            _disable_network_merge_in(sd)
            sd.gradient_checkpointing = bool(
                getattr(self.train_config, "gradient_checkpointing", True)
            )
        self.internal_hook_before_train_loop()

    def hook_after_sd_init_before_load(self):
        """
        Called from BaseSDTrainProcess immediately after self.sd is constructed,
        but before sd.load_model(). We use this hook to mark the model as
        flow-matching while preserving DiffusionTrainer's existing behavior.
        """
        # Preserve DiffusionTrainer logic (status updates, hooks, etc.)
        super().hook_after_sd_init_before_load()

        # Make sure the model is treated as flow-matching by SDTrainer logic.
        sd = getattr(self, "sd", None)
        if sd is not None:
            if hasattr(sd, "is_flow_matching"):
                sd.is_flow_matching = True
            # So load_model can keep DiT/VAE off CUDA while unquantized TE is resident.
            sd._cache_text_embeddings = bool(
                getattr(self, "is_caching_text_embeddings", False)
            )

    def _aggregate_flow_matching_mse_loss(
        self,
        pred,
        target,
        timesteps,
        mask_multiplier,
        noise_pred,
        prior_pred,
        batch,
    ):
        if not self.use_diffsynth_training_loop:
            self._skip_post_timestep_weighting_once = False
            return super()._aggregate_flow_matching_mse_loss(
                pred,
                target,
                timesteps,
                mask_multiplier,
                noise_pred,
                prior_pred,
                batch,
            )
        if self.train_config.do_prior_divergence and prior_pred is not None:
            self._skip_post_timestep_weighting_once = False
            return super()._aggregate_flow_matching_mse_loss(
                pred,
                target,
                timesteps,
                mask_multiplier,
                noise_pred,
                prior_pred,
                batch,
            )
        from . import diffsynth_training as dst

        weighting_scheme = (
            "weighted" if self.train_config.timestep_weighting == "weighted" else "linear"
        )
        w = self.sd.noise_scheduler.get_weights_for_timesteps(
            timesteps,
            v2=self.train_config.linear_timesteps2,
            timestep_type=weighting_scheme,
        )
        # This path applies DiffSynth timestep weights inside aggregate_flow_matching_mse_diffsynth.
        # Skip the generic post-loss weighting pass in SDTrainer.calculate_loss for this batch.
        self._skip_post_timestep_weighting_once = True
        return dst.aggregate_flow_matching_mse_diffsynth(
            pred,
            target,
            timesteps,
            w,
            mask_multiplier,
            noise_pred,
            train_turbo=self.train_config.train_turbo,
            log_writer=self.writer,
            step_num=self.step_num,
            is_main_process=self.accelerator.is_main_process,
            log_every=getattr(self.logging_config, "log_every", None),
        )

    def _apply_flow_timestep_element_weights(self, loss, timesteps):
        if getattr(self, "_skip_post_timestep_weighting_once", False):
            self._skip_post_timestep_weighting_once = False
            return loss
        return super()._apply_flow_timestep_element_weights(loss, timesteps)


class ZImageDiffSynthTrainerExtension(Extension):
    uid = "z_image_diffsynth_trainer"
    name = "Z-Image DiffSynth Trainer"

    @classmethod
    def get_process(cls):
        return ZImageDiffSynthTrainer
