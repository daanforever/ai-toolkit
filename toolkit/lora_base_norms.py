"""Original dense projection norms captured while a transformer is loaded.

The heatmap uses these scalars as ``||W0||_F``. The capture keeps one row block
in flight and stores two floats per projection, not a second copy of the model.
"""

from __future__ import annotations

import math
import os
from typing import Dict, Optional

import torch
from torch import nn

_NORM_EPS = 1e-12
_CHUNK_BYTES = 1_048_576
_FLOAT_DTYPES = (torch.float64, torch.float32, torch.float16, torch.bfloat16)
_SUPPORTED_ARCH = frozenset({"zimage", "zimage_diffsynth"})

ASSISTANT_BASE_ERROR = (
    "base norms are not read when an assistant LoRA or accuracy recovery adapter changes the base weights"
)
AMBIGUOUS_BASE_ERROR = "ambiguous training base: turbo_teacher_weight and turbo_lora are both true"


class ProjectionNorm:
    """Frobenius norm and RMS of one dense ``out x in`` projection."""

    def __init__(self, frobenius: float, rms: float, out_features: int, in_features: int, ambiguous: bool = False):
        self.frobenius = frobenius
        self.rms = rms
        self.out_features = out_features
        self.in_features = in_features
        self.ambiguous = ambiguous


class BaseNormSnapshot:
    """Norms for one loaded transformer, or a reason they cannot be used."""

    def __init__(
        self,
        reference: str,
        path: Optional[str],
        source: str,
        verified_snapshot: bool,
        norms: Dict[str, ProjectionNorm],
        error: Optional[str],
    ):
        self.reference = reference
        self.path = path
        self.source = source
        self.config_source = "loaded_weights"
        self.pinned = False
        self.verified_snapshot = verified_snapshot
        self.norms = norms
        self.error = error

    def as_meta(self) -> Optional[dict]:
        if self.reference == "":
            return None
        return {
            "reference": self.reference,
            "path": self.path,
            "source": self.source,
            "config_source": self.config_source,
            "pinned": self.pinned,
            "verified_snapshot": self.verified_snapshot,
        }


def is_checkpoint_rank() -> bool:
    """True on the process that writes checkpoints. Other ranks skip the capture."""
    rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK"))
    if rank not in (None, "", "0"):
        return False
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def canonical_projection_stem(parameter_name: str) -> Optional[str]:
    """Module path for a ``.weight`` parameter, without a leading ``_inner_dit`` wrapper."""
    if not parameter_name.endswith(".weight"):
        return None
    stem = parameter_name[: -len(".weight")]
    if stem.startswith("_inner_dit."):
        stem = stem[len("_inner_dit.") :]
    stem = stem.replace("._inner_dit.", ".")
    if stem == "" or stem.startswith("lora_") or ".lora_" in stem:
        return None
    return stem


def underscore_module_alias(module: str) -> Optional[str]:
    """Kohya underscore LoRA prefix, normalized to the captured stem with ``.`` turned into ``_``.

    ``lora_transformer__inner_dit_layers_0_attention_to_q`` becomes
    ``layers_0_attention_to_q``, which is ``layers.0.attention.to_q`` with dots replaced.
    Dotted module names return ``None``; those use the checkpoint key candidates instead.
    """
    if "." in module:
        return None
    text = module
    for prefix in ("lora_transformer_", "lora_unet_"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    while text.startswith("_") and text.lstrip("_").startswith("inner_dit_"):
        text = text[1:]
    if text.startswith("inner_dit_"):
        text = text[len("inner_dit_") :]
    if text == "":
        return None
    return text


def stem_alias(stem: str) -> str:
    """``layers.0.attention.to_q`` -> ``layers_0_attention_to_q``."""
    return stem.replace(".", "_")


def _plain_matrix(tensor: torch.Tensor) -> bool:
    if not torch.is_tensor(tensor) or tensor.ndim != 2:
        return False
    if tensor.dtype not in _FLOAT_DTYPES:
        return False
    if type(tensor) not in (torch.Tensor, nn.Parameter):
        return False
    if getattr(tensor, "device", None) is not None and tensor.device.type == "meta":
        return False
    return True


def dense_fro_rms(weight: torch.Tensor) -> Optional[tuple]:
    """``(||W||_F, RMS)`` from row blocks of fp32 squares. ``None`` when a value is non-finite."""
    if not _plain_matrix(weight):
        return None
    rows = int(weight.shape[0])
    cols = int(weight.shape[1])
    numel = rows * cols
    if numel <= 0:
        return None
    bytes_per_row = cols * 4
    chunk_rows = rows if bytes_per_row <= 0 else max(1, min(rows, _CHUNK_BYTES // bytes_per_row))
    energy = torch.zeros((), dtype=torch.float32, device=weight.device)
    with torch.no_grad():
        for start in range(0, rows, chunk_rows):
            block = weight.detach()[start : start + chunk_rows].to(dtype=torch.float32)
            if not bool(torch.all(torch.isfinite(block))):
                del block
                return None
            energy = energy + torch.sum(block * block)
            del block
    fro = float(torch.sqrt(energy).item())
    rms = fro / math.sqrt(float(numel))
    del energy
    if not math.isfinite(fro) or not math.isfinite(rms):
        return None
    return fro, rms


def capture_dense_projection_norms(module: nn.Module) -> Dict[str, ProjectionNorm]:
    """Scan 2D floating weights already on ``module``. Two names that collapse to one stem are ambiguous."""
    norms: Dict[str, ProjectionNorm] = {}
    for name, parameter in module.named_parameters():
        stem = canonical_projection_stem(name)
        if stem is None:
            continue
        if stem in norms:
            norms[stem] = ProjectionNorm(0.0, 0.0, 0, 0, ambiguous=True)
            continue
        measured = dense_fro_rms(parameter)
        if measured is None:
            continue
        fro, rms = measured
        norms[stem] = ProjectionNorm(fro, rms, int(parameter.shape[0]), int(parameter.shape[1]))
    return norms


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""


def base_blocked_reason(model_config: object) -> Optional[str]:
    """Assistant merge and accuracy recovery replace the dense weight the LoRA is added to."""
    if model_config is None:
        return None
    assistant = getattr(model_config, "assistant_lora_path", None)
    recovery = getattr(model_config, "accuracy_recovery_adapter", None)
    qtype = getattr(model_config, "qtype", None)
    if _nonempty(assistant) or _nonempty(recovery) or (isinstance(qtype, str) and "|" in qtype):
        return ASSISTANT_BASE_ERROR
    return None


def _local_dir(reference: str) -> Optional[str]:
    if isinstance(reference, str) and os.path.isdir(reference):
        return os.path.abspath(reference)
    return None


def capture_loaded_base(model: object, role: str, module: nn.Module, reference: str, source: str) -> None:
    """Store main or sampling norms on ``model`` before quantization or adapter merge.

    Non-writing ranks do nothing. A capture failure is stored on the snapshot and does not
    raise, so model load continues.
    """
    if role not in ("main", "sampling"):
        raise ValueError(f"unknown base norm role {role}")
    if not is_checkpoint_rank():
        return
    text = reference.strip() if isinstance(reference, str) else ""
    local = _local_dir(text)
    snapshot = BaseNormSnapshot(
        reference=text,
        path=local,
        source=source,
        verified_snapshot=local is not None,
        norms={},
        error=base_blocked_reason(getattr(model, "model_config", None)),
    )
    if snapshot.error is None and module is not None:
        try:
            snapshot.norms = capture_dense_projection_norms(module)
        except Exception as exc:
            snapshot.error = f"base norms could not be captured: {exc}"
            from toolkit.print import print_acc

            print_acc(f"LoRA heatmap base norms were not captured: {exc}")
    cache = getattr(model, "_heatmap_base_norms", None)
    if not isinstance(cache, dict):
        cache = {}
        setattr(model, "_heatmap_base_norms", cache)
    cache[role] = snapshot


def _unsupported(arch: object) -> BaseNormSnapshot:
    shown = arch if isinstance(arch, str) and arch.strip() != "" else "unknown"
    return BaseNormSnapshot("", None, "name_or_path", False, {}, f"base norms are not supported for arch {shown}")


def _flag_error(train: object) -> Optional[str]:
    if train is None:
        return None
    teacher = getattr(train, "turbo_teacher_weight", None)
    turbo_lora = getattr(train, "turbo_lora", None)
    if teacher is not None and not isinstance(teacher, bool):
        return "turbo_teacher_weight is not a boolean"
    if turbo_lora is not None and not isinstance(turbo_lora, bool):
        return "turbo_lora is not a boolean"
    if teacher is True and turbo_lora is True:
        return AMBIGUOUS_BASE_ERROR
    return None


def _distinct_sampling(model: object) -> bool:
    config = getattr(model, "model_config", None)
    if config is None:
        return False
    sampling = getattr(config, "sampling_name_or_path", None)
    main = getattr(config, "name_or_path", None)
    if not isinstance(sampling, str) or sampling.strip() == "":
        return False
    return sampling != main


def resolve_base_snapshot(network: object) -> BaseNormSnapshot:
    """Pick the norms of the transformer the active training adapter is applied to."""
    base = None
    ref = getattr(network, "base_model_ref", None) if network is not None else None
    if callable(ref):
        base = ref()
    if base is None:
        return _unsupported(None)
    arch = getattr(base, "arch", None)
    if arch not in _SUPPORTED_ARCH:
        return _unsupported(arch)
    train = getattr(base, "_heatmap_train_config", None)
    flag_error = _flag_error(train)
    if flag_error is not None:
        return BaseNormSnapshot("", None, "name_or_path", False, {}, flag_error)
    teacher = bool(getattr(train, "turbo_teacher_weight", False)) if train is not None else False
    wants_sampling = teacher or bool(getattr(base, "_train_on_turbo", False))
    cache = getattr(base, "_heatmap_base_norms", None)
    cache = cache if isinstance(cache, dict) else {}
    if wants_sampling and _distinct_sampling(base):
        snapshot = cache.get("sampling")
        if isinstance(snapshot, BaseNormSnapshot):
            return snapshot
        return BaseNormSnapshot("", None, "sampling_name_or_path", False, {}, "sampling base norms were not captured")
    snapshot = cache.get("main")
    if isinstance(snapshot, BaseNormSnapshot):
        return snapshot
    return BaseNormSnapshot("", None, "name_or_path", False, {}, "base norms were not captured")


def norm_eps() -> float:
    return _NORM_EPS
