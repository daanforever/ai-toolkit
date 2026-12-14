"""Per-module LoRA weight heatmap from a ``.safetensors`` file.

Supported tensors, per module prefix. ``lora_A`` is down and ``lora_B`` is up:

- ``{prefix}.lora_down.weight`` or ``{prefix}.lora_A.weight``, shape ``(rank, in)``
- ``{prefix}.lora_up.weight`` or ``{prefix}.lora_B.weight``, shape ``(out, rank)``
- ``{prefix}.alpha`` optional scalar

``dW = scale * up @ down``. A serialized alpha uses ``scale = alpha / rank``
(missing or zero alpha on a down/up module uses ``scale = 1``). An A/B module
without alpha uses a scale spec when one is supplied, including
``alpha / sqrt(rank)`` for rsLoRA. Without a spec its update magnitude is null.

Metrics, computed in fp32 from ``rank x rank`` Gram matrices so ``dW`` is never
materialized:

- ``frobenius``: ``||dW||_F``
- ``balance``: ``||up||_F / ||down||_F``
- ``stable_rank``: ``||dW||_F^2 / ||dW||_2^2``
- ``effective_rank``: ``exp(entropy(singular values))``

A zero down or up matrix makes the ratio and both ranks undefined; those cells
are ``null``. ``frobenius`` is ``0`` when the product is zero and the scale is known.

``compute_base_norms`` reads matching original projection tensors and returns
``||W||_F`` and ``RMS(W) = ||W||_F / sqrt(numel)``. It does not build ``dW``.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
import uuid
from collections import OrderedDict
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
from safetensors import SafetensorError, safe_open

from toolkit.lora_base_norms import (
    BaseNormSnapshot,
    ProjectionNorm,
    norm_eps,
    resolve_base_snapshot,
    stem_alias,
    underscore_module_alias,
)
from toolkit.lora_block_index import parse_lora_row_col as _parse_row_col
from toolkit.lora_block_index import row_sort_key as _row_sort_key

DOWN_SUFFIX = ".lora_down.weight"
UP_SUFFIX = ".lora_up.weight"
A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"
ALPHA_SUFFIX = ".alpha"

METRIC_FROBENIUS = "frobenius"
METRIC_BALANCE = "balance"
METRIC_STABLE_RANK = "stable_rank"
METRIC_EFFECTIVE_RANK = "effective_rank"
METRIC_NAMES = (
    METRIC_FROBENIUS,
    METRIC_BALANCE,
    METRIC_STABLE_RANK,
    METRIC_EFFECTIVE_RANK,
)

_NORM_EPS = 1e-12
_FRO2_ROUNDTRIP = 1e-5
_BASE_DTYPES = frozenset({"F64", "F32", "F16", "BF16"})
_INDEX_NAME = "diffusion_pytorch_model.safetensors.index.json"
_SINGLE_NAME = "diffusion_pytorch_model.safetensors"
_WRAPPER_PREFIXES = (
    "base_model.model.",
    "lora_transformer.",
    "diffusion_model.",
    "transformer.",
    "_inner_dit.",
)
_SUPPORTED_ARCH = frozenset({"zimage", "zimage_diffsynth"})
HEATMAP_SCHEMA = 1
HEATMAP_ID_KEY = "aitk_heatmap_id"
HEATMAP_DIR = ".heatmaps"
_HEATMAP_ID_RE = re.compile(r"^[0-9a-fA-F]{32}$")
_MAX_HEADER_BYTES = 8_000_000
_SCALE_TYPES = frozenset({"lora", "peft"})

Cell = Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]
ScaleSpec = Tuple[float, bool]


class UnsupportedLoRAFormat(ValueError):
    """Checkpoint is not a 2D down/up or A/B LoRA."""


class BaseUnavailable(Exception):
    """The original checkpoint cannot be used for relative update."""


def _kind(key: str) -> str:
    if key.endswith(DOWN_SUFFIX):
        return "down"
    if key.endswith(UP_SUFFIX):
        return "up"
    if key.endswith(A_SUFFIX):
        return "down_a"
    if key.endswith(B_SUFFIX):
        return "up_b"
    if key.endswith(ALPHA_SUFFIX):
        return "alpha"
    if "lora_magnitude" in key or key.endswith(".magnitude"):
        return "dora"
    if ".lora_A" in key or key.endswith(".lora_A") or ".lora_B" in key or key.endswith(".lora_B"):
        return "peft_other"
    tail = key.rsplit(".", 1)[-1]
    if tail.startswith(("lokr_", "loha_")) or ".lokr_" in key or ".loha_" in key or "hada_" in key:
        return "lycoris"
    return "other"


def _suffix_for(kind: str) -> str:
    return {
        "down": DOWN_SUFFIX,
        "up": UP_SUFFIX,
        "down_a": A_SUFFIX,
        "up_b": B_SUFFIX,
        "alpha": ALPHA_SUFFIX,
    }[kind]


def _spelling(kind: str) -> str:
    if kind in ("down", "up"):
        return "downup"
    if kind in ("down_a", "up_b"):
        return "ab"
    return ""


def _stored_kind(kind: str) -> str:
    if kind in ("down", "down_a"):
        return "down"
    if kind in ("up", "up_b"):
        return "up"
    return kind


def _reject_unsupported(keys: Sequence[str]) -> None:
    peft_key = None
    lycoris_key = None
    dora_key = None
    has_factor = False
    for key in keys:
        kind = _kind(key)
        if kind in ("down", "down_a"):
            has_factor = True
        elif kind == "peft_other" and peft_key is None:
            peft_key = key
        elif kind == "lycoris" and lycoris_key is None:
            lycoris_key = key
        elif kind == "dora" and dora_key is None:
            dora_key = key
    if lycoris_key is not None:
        raise UnsupportedLoRAFormat(
            f"LyCORIS/LoKr weights are not supported (found {lycoris_key}). Expected lora_down/lora_up."
        )
    if dora_key is not None:
        raise UnsupportedLoRAFormat(
            f"DoRA weights are not supported (found {dora_key}). Expected lora_down/lora_up or lora_A/lora_B weights."
        )
    if peft_key is not None:
        raise UnsupportedLoRAFormat(
            f"PEFT lora_A/lora_B weights are not supported (found {peft_key}). Expected lora_A.weight/lora_B.weight."
        )
    if not has_factor:
        raise UnsupportedLoRAFormat(
            "No lora_down.weight or lora_A.weight tensors found. Expected a LoRA safetensors file."
        )


def _scale(alpha: Optional[torch.Tensor], rank: int) -> float:
    if alpha is None:
        return 1.0
    if alpha.ndim != 0 and alpha.numel() != 1:
        raise ValueError(f"alpha must be a scalar, got shape {tuple(alpha.shape)}")
    value = float(alpha.detach().to(dtype=torch.float32, device="cpu").reshape(()).item())
    if not math.isfinite(value):
        raise ValueError(f"alpha is not finite: {value}")
    if value == 0.0:
        return 1.0
    return value / float(rank)


def parse_scale_spec(payload: Optional[Mapping[str, object]]) -> Optional[ScaleSpec]:
    """Return ``(alpha, use_rslora)`` for A/B modules that have no serialized alpha."""
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise ValueError("scale spec must be an object")
    alpha = payload.get("alpha")
    use_rslora = payload.get("use_rslora", False)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)):
        raise ValueError("scale spec alpha must be a finite number")
    if float(alpha) < 0:
        raise ValueError("scale spec alpha must be >= 0")
    if not isinstance(use_rslora, bool):
        raise ValueError("scale spec use_rslora must be a bool")
    return float(alpha), use_rslora


def _configured_scale(rank: int, spec: ScaleSpec) -> float:
    alpha, use_rslora = spec
    alpha_value = float(rank) if alpha == 0.0 else alpha
    if use_rslora:
        return alpha_value / math.sqrt(float(rank))
    return alpha_value / float(rank)


def _singular_values(down: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Singular values of ``up @ down`` without building the ``out x in`` matrix.

    When both factors are at least ``rank``-wide, a reduced QR reduces the product
    to a ``rank x rank`` core. Smaller factors fall back to the product itself,
    which is then smaller than ``rank`` on one side.
    """
    rank, in_features = down.shape
    out_features, up_rank = up.shape
    if up_rank != rank:
        raise ValueError(f"rank mismatch: down {tuple(down.shape)} up {tuple(up.shape)}")
    if in_features >= rank and out_features >= rank:
        _q_down, r_down = torch.linalg.qr(down.transpose(0, 1), mode="reduced")
        _q_up, r_up = torch.linalg.qr(up, mode="reduced")
        return torch.linalg.svdvals(r_up @ r_down.transpose(0, 1))
    return torch.linalg.svdvals(up @ down)


def _ranks(sigmas: torch.Tensor) -> Tuple[Optional[float], Optional[float]]:
    finite = torch.isfinite(sigmas)
    if not bool(torch.all(finite)):
        raise ValueError("singular values are not finite")
    clipped = sigmas.clamp(min=0)
    sigma_max = clipped.max()
    if float(sigma_max) <= _NORM_EPS:
        return None, None
    total = torch.sum(clipped)
    probs = clipped / total
    probs = probs[probs > 0]
    entropy = -torch.sum(probs * torch.log(probs))
    effective = float(torch.exp(entropy))
    stable = float(torch.sum(clipped * clipped) / (sigma_max * sigma_max))
    return stable, effective


def _finite(value: float, label: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{label} is not finite: {value}")
    return value


def _module_metrics(
    down: torch.Tensor,
    up: torch.Tensor,
    alpha: Optional[torch.Tensor],
    spelling: str,
    scale_spec: Optional[ScaleSpec],
) -> Cell:
    if down.ndim != 2 or up.ndim != 2:
        raise UnsupportedLoRAFormat(
            f"non-matrix LoRA weights down={tuple(down.shape)} up={tuple(up.shape)}. Conv LoRA is not supported."
        )
    matrix_down = down.detach().to(dtype=torch.float32, device="cpu")
    matrix_up = up.detach().to(dtype=torch.float32, device="cpu")
    if matrix_down.shape[0] != matrix_up.shape[1]:
        raise ValueError(
            f"rank mismatch: down {tuple(matrix_down.shape)} up {tuple(matrix_up.shape)}"
        )
    rank = int(matrix_down.shape[0])
    if rank < 1:
        raise ValueError(f"invalid LoRA rank {rank}")
    if spelling == "ab" and alpha is None:
        scale = None if scale_spec is None else _configured_scale(rank, scale_spec)
    else:
        scale = _scale(alpha, rank)
    gram_down = matrix_down @ matrix_down.transpose(0, 1)
    gram_up = matrix_up.transpose(0, 1) @ matrix_up
    fro2 = float(torch.sum(gram_up * gram_down.transpose(0, 1)))
    reference = float(torch.trace(gram_down) + torch.trace(gram_up)) + 1.0
    if fro2 < 0:
        if abs(fro2) <= _FRO2_ROUNDTRIP * reference:
            fro2 = 0.0
        else:
            raise ValueError(f"negative Frobenius energy {fro2}")
    frobenius = None if scale is None else _finite(scale * math.sqrt(fro2), METRIC_FROBENIUS)
    norm_down = float(torch.sqrt(torch.clamp(torch.trace(gram_down), min=0)))
    norm_up = float(torch.sqrt(torch.clamp(torch.trace(gram_up), min=0)))
    if norm_down <= _NORM_EPS or norm_up <= _NORM_EPS:
        return frobenius, None, None, None
    balance = _finite(norm_up / norm_down, METRIC_BALANCE)
    stable, effective = _ranks(_singular_values(matrix_down, matrix_up))
    if stable is not None:
        stable = _finite(stable, METRIC_STABLE_RANK)
    if effective is not None:
        effective = _finite(effective, METRIC_EFFECTIVE_RANK)
    return frobenius, balance, stable, effective


def _training_step(metadata: Optional[dict]) -> Tuple[Optional[int], Optional[int]]:
    if not metadata:
        return None, None
    raw = metadata.get("training_info")
    if raw is None or raw == "":
        return None, None
    if isinstance(raw, str):
        info = json.loads(raw)
    elif isinstance(raw, dict):
        info = raw
    else:
        raise ValueError("training_info metadata is not an object")
    if not isinstance(info, dict):
        raise ValueError("training_info metadata is not an object")
    step = info.get("step")
    epoch = info.get("epoch")
    return (None if step is None else int(step), None if epoch is None else int(epoch))


def _suffix_module(key: str, suffix: str) -> str:
    if not key.endswith(suffix):
        raise ValueError(f"key {key} does not end with {suffix}")
    module = key[: -len(suffix)]
    if module == "":
        raise ValueError(f"empty module prefix in {key}")
    return module


def _blank(rows: Sequence[str], cols: Sequence[str]) -> List[List[Optional[float]]]:
    return [[None for _col in cols] for _row in rows]


def _strip_known_wrappers(module: str) -> Optional[str]:
    text = module.replace("._inner_dit.", ".")
    changed = True
    while changed:
        changed = False
        for prefix in _WRAPPER_PREFIXES:
            if text.startswith(prefix):
                text = text[len(prefix) :]
                changed = True
    if text == "" or text.startswith("lora_") or ".." in text or " " in text:
        return None
    return text


def base_key_candidates(module: str) -> List[str]:
    """Exact base keys for a dotted LoRA prefix. Underscore names return none."""
    if "." not in module:
        return []
    stripped = _strip_known_wrappers(module)
    if stripped is None:
        return []
    keys: List[str] = []
    for stem in (stripped, module):
        if stem.startswith("lora_"):
            continue
        key = f"{stem}.weight"
        if key not in keys:
            keys.append(key)
    return keys


class _BaseStore:
    def __init__(self, model_root: str):
        nested = os.path.join(model_root, "transformer")
        self.root = nested if os.path.isdir(nested) else model_root
        index_path = os.path.join(self.root, _INDEX_NAME)
        single_path = os.path.join(self.root, _SINGLE_NAME)
        self._handles: Dict[str, object] = {}
        self._single_keys: Optional[set] = None
        if os.path.isfile(index_path):
            try:
                with open(index_path, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except json.JSONDecodeError as exc:
                raise BaseUnavailable(f"base index is not JSON: {exc}") from exc
            weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
            if not isinstance(weight_map, dict):
                raise BaseUnavailable("base index has no weight_map")
            self._weight_map = weight_map
            self._single_path = None
        elif os.path.isfile(single_path):
            self._weight_map = None
            self._single_path = single_path
        else:
            raise BaseUnavailable("base checkpoint layout is not a Diffusers single file or index")

    def close(self) -> None:
        for handle in self._handles.values():
            handle.__exit__(None, None, None)
        self._handles.clear()

    def _open(self, path: str):
        handle = self._handles.get(path)
        if handle is None:
            handle = safe_open(path, framework="pt", device="cpu")
            self._handles[path] = handle
        return handle

    def _shard_path(self, key: str) -> Optional[str]:
        if self._single_path is not None:
            if self._single_keys is None:
                self._single_keys = set(self._open(self._single_path).keys())
            if key not in self._single_keys:
                return None
            return self._single_path
        shard = self._weight_map.get(key)
        if shard is None:
            return None
        if not isinstance(shard, str) or shard == "":
            raise BaseUnavailable(f"base index shard for {key} is not a file name")
        parts = shard.replace("\\", "/").split("/")
        if os.path.isabs(shard) or any(part == ".." or part == "" for part in parts):
            raise BaseUnavailable(f"base index shard for {key} is not a local file name")
        path = os.path.join(self.root, shard)
        if not os.path.isfile(path):
            raise BaseUnavailable(f"base shard is missing: {shard}")
        return path

    def describe(self, key: str) -> Optional[Tuple[Tuple[int, ...], str]]:
        path = self._shard_path(key)
        if path is None:
            return None
        handle = self._open(path)
        if key not in handle.keys():
            return None
        view = handle.get_slice(key)
        return tuple(int(dim) for dim in view.get_shape()), str(view.get_dtype())

    def fro_rms(self, key: str) -> Tuple[float, float]:
        path = self._shard_path(key)
        if path is None:
            raise BaseUnavailable(f"base tensor disappeared: {key}")
        tensor = self._open(path).get_tensor(key)
        values = tensor.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
        del tensor
        if not bool(torch.all(torch.isfinite(values))):
            raise ValueError("non-finite")
        energy = torch.sum(values * values)
        fro = float(torch.sqrt(energy))
        rms = fro / math.sqrt(float(values.numel()))
        del values
        if not math.isfinite(fro) or not math.isfinite(rms):
            raise ValueError("non-finite")
        return fro, rms


def _resolve_base_dir(spec: Mapping[str, object]) -> str:
    reference = spec.get("reference")
    arch = spec.get("arch")
    revision = spec.get("revision")
    if not isinstance(reference, str) or reference.strip() == "":
        raise BaseUnavailable("base reference is missing")
    if not isinstance(arch, str) or arch not in _SUPPORTED_ARCH:
        raise BaseUnavailable(f"base norms are not supported for arch {arch}")
    if revision is not None and not isinstance(revision, str):
        raise BaseUnavailable("base revision must be a string")
    reference = reference.strip()
    if os.path.isdir(reference):
        return os.path.abspath(reference)
    if os.path.isfile(reference) or os.path.isabs(reference) or (len(reference) > 2 and reference[1] == ":"):
        raise BaseUnavailable(f"base checkpoint was not found at {reference}")
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import (
            HFValidationError,
            LocalEntryNotFoundError,
            OfflineModeIsEnabled,
            RevisionNotFoundError,
        )
    except ImportError as exc:
        raise BaseUnavailable("huggingface_hub is not installed") from exc
    kwargs = {"repo_id": reference, "local_files_only": True}
    if isinstance(revision, str) and revision != "":
        kwargs["revision"] = revision
    try:
        return snapshot_download(**kwargs)
    except (LocalEntryNotFoundError, RevisionNotFoundError, HFValidationError, OfflineModeIsEnabled, OSError, ValueError) as exc:
        raise BaseUnavailable(f"base checkpoint is not in the local Hugging Face cache: {reference}") from exc


def _group_keys(keys: Sequence[str]) -> Dict[str, Dict[str, str]]:
    grouped: Dict[str, Dict[str, str]] = {}
    for key in keys:
        kind = _kind(key)
        if kind not in ("down", "up", "down_a", "up_b", "alpha"):
            continue
        module = _suffix_module(key, _suffix_for(kind))
        bucket = grouped.setdefault(module, {})
        spelling = _spelling(kind)
        if spelling and "spelling" in bucket and bucket["spelling"] != spelling:
            raise ValueError(f"conflicting LoRA factor names for {module}")
        stored = _stored_kind(kind)
        if stored in bucket:
            raise ValueError(f"duplicate {stored} tensor for {module}")
        if spelling:
            bucket["spelling"] = spelling
        bucket[stored] = key
    return grouped


def _ordered_modules(grouped: Mapping[str, Mapping[str, str]]) -> Tuple[List[str], List[str], Dict[str, Tuple[str, str]]]:
    cells: Dict[Tuple[str, str], str] = {}
    for module in grouped:
        parts = grouped[module]
        if "down" not in parts or "up" not in parts:
            raise ValueError(f"LoRA module {module} is missing lora_down/lora_A or lora_up/lora_B")
        row, col = _parse_row_col(module)
        if (row, col) in cells:
            raise ValueError(f"duplicate heatmap cell {row} / {col} from {module}")
        cells[(row, col)] = module
    if not cells:
        raise UnsupportedLoRAFormat("No LoRA modules could be scored.")
    rows = sorted({row for row, _col in cells}, key=_row_sort_key)
    cols = sorted({col for _row, col in cells})
    return rows, cols, cells


def _score_modules(
    keys: Sequence[str],
    get_tensor,
    scale_spec: Optional[Mapping[str, object]],
    metadata: Optional[dict],
    file_info: dict,
) -> dict:
    _reject_unsupported(keys)
    spec = parse_scale_spec(scale_spec)
    grouped = _group_keys(keys)
    rows, cols, cells = _ordered_modules(grouped)
    row_index = {row: index for index, row in enumerate(rows)}
    col_index = {col: index for index, col in enumerate(cols)}
    matrices = {name: _blank(rows, cols) for name in METRIC_NAMES}
    for (row, col), module in cells.items():
        parts = grouped[module]
        metrics = _module_metrics(
            get_tensor(parts["down"]),
            get_tensor(parts["up"]),
            get_tensor(parts["alpha"]) if "alpha" in parts else None,
            str(parts.get("spelling", "downup")),
            spec,
        )
        i = row_index[row]
        j = col_index[col]
        for name, value in zip(METRIC_NAMES, metrics):
            matrices[name][i][j] = value
    step, epoch = _training_step(metadata)
    return {
        "file": {
            "filename": file_info["filename"],
            "path": file_info["path"],
            "mtime_ms": file_info["mtime_ms"],
            "step": step,
            "epoch": epoch,
        },
        "rows": rows,
        "cols": cols,
        "metrics": matrices,
    }


def score_lora_tensors(
    tensors: Mapping[str, torch.Tensor],
    scale_spec: Optional[Mapping[str, object]] = None,
    metadata: Optional[dict] = None,
    *,
    filename: str = "",
    path: str = "",
    mtime_ms: int = 0,
) -> dict:
    """Score an in-memory LoRA state dict. ``scale_spec`` applies only to A/B modules without alpha."""
    file_info = {"filename": filename, "path": path, "mtime_ms": mtime_ms}
    return _score_modules(list(tensors.keys()), tensors.__getitem__, scale_spec, metadata, file_info)


def compute_lora_heatmap(path: str, scale_spec: Optional[Mapping[str, object]] = None) -> dict:
    """Read ``path`` and return rows, columns, metrics, and file metadata.

    The process stays on CPU. ``rows`` are block ids (``layers_0``, ``noise_refiner_1``,
    or ``other`` when the key has no block index). ``cols`` are the module names
    under that block. Missing pairs are JSON ``null``. ``scale_spec`` applies only
    to A/B modules that do not store alpha.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        metadata = handle.metadata()
        file_info = {
            "filename": os.path.basename(path),
            "path": os.path.abspath(path),
            "mtime_ms": int(os.path.getmtime(path) * 1000),
        }
        return _score_modules(keys, handle.get_tensor, scale_spec, metadata, file_info)


def _expected_shape(handle, down_key: str, up_key: str) -> Tuple[int, int]:
    down_shape = tuple(int(dim) for dim in handle.get_slice(down_key).get_shape())
    up_shape = tuple(int(dim) for dim in handle.get_slice(up_key).get_shape())
    if len(down_shape) != 2 or len(up_shape) != 2:
        raise UnsupportedLoRAFormat(
            f"non-matrix LoRA weights down={down_shape} up={up_shape}. Conv LoRA is not supported."
        )
    if down_shape[0] != up_shape[1]:
        raise ValueError(f"rank mismatch: down {down_shape} up {up_shape}")
    return up_shape[0], down_shape[1]


def compute_base_norms(path: str, spec: Mapping[str, object]) -> dict:
    """Return ``||W||_F`` and RMS for each LoRA cell, without scoring the LoRA."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        _reject_unsupported(keys)
        grouped = _group_keys(keys)
        rows, cols, cells = _ordered_modules(grouped)
        expected = {
            module: _expected_shape(handle, str(parts["down"]), str(parts["up"]))
            for module, parts in grouped.items()
            if "down" in parts and "up" in parts
        }
    base_norm = _blank(rows, cols)
    base_rms = _blank(rows, cols)
    row_index = {row: index for index, row in enumerate(rows)}
    col_index = {col: index for index, col in enumerate(cols)}
    try:
        model_root = _resolve_base_dir(spec)
    except BaseUnavailable as exc:
        return {
            "base_error": str(exc),
            "base_path": None,
            "rows": rows,
            "cols": cols,
            "base_norm": base_norm,
            "base_rms": base_rms,
        }
    try:
        store = _BaseStore(model_root)
    except BaseUnavailable as exc:
        return {
            "base_error": str(exc),
            "base_path": os.path.abspath(model_root),
            "rows": rows,
            "cols": cols,
            "base_norm": base_norm,
            "base_rms": base_rms,
        }
    matched = 0
    recognized = 0
    try:
        for (row, col), module in cells.items():
            usable: List[Tuple[float, float]] = []
            shape_hits = 0
            for key in base_key_candidates(module):
                described = store.describe(key)
                if described is None:
                    continue
                shape, dtype = described
                if shape != expected[module]:
                    continue
                if dtype not in _BASE_DTYPES:
                    if dtype.startswith("F8"):
                        raise BaseUnavailable(f"quantized base weights are not supported ({dtype})")
                    continue
                shape_hits += 1
                try:
                    usable.append(store.fro_rms(key))
                except ValueError:
                    continue
            if len(usable) == 1 and shape_hits == 1:
                fro, rms = usable[0]
                base_norm[row_index[row]][col_index[col]] = fro
                base_rms[row_index[row]][col_index[col]] = rms
                matched += 1
            elif shape_hits:
                recognized += 1
    except BaseUnavailable as exc:
        return {
            "base_error": str(exc),
            "base_path": os.path.abspath(model_root),
            "rows": rows,
            "cols": cols,
            "base_norm": _blank(rows, cols),
            "base_rms": _blank(rows, cols),
        }
    finally:
        store.close()
    error = None if matched or recognized else "No LoRA module matched a base weight"
    return {
        "base_error": error,
        "base_path": os.path.abspath(model_root),
        "rows": rows,
        "cols": cols,
        "base_norm": base_norm,
        "base_rms": base_rms,
    }


def relative_percent(frobenius: Optional[float], base_norm: Optional[float]) -> Optional[float]:
    """``100 * ||dW||_F / ||W||_F``. Zero update with a usable base is ``0``."""
    if frobenius is None or base_norm is None:
        return None
    if not math.isfinite(frobenius) or not math.isfinite(base_norm) or not base_norm > norm_eps():
        return None
    value = (100.0 * frobenius) / base_norm
    return value if math.isfinite(value) else None


def scale_spec_from_network(network: object) -> Optional[dict]:
    """Alpha and rsLoRA flag for A/B modules that do not store alpha. Native alpha ignores this."""
    config = getattr(network, "network_config", None) if network is not None else None
    if config is None:
        return None
    net_type = str(getattr(config, "type", "") or "").lower()
    if net_type not in _SCALE_TYPES:
        return None
    alpha = getattr(config, "linear_alpha", None)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) or float(alpha) < 0:
        return None
    kwargs = getattr(config, "network_kwargs", None) or {}
    if not isinstance(kwargs, dict):
        return None
    use_rslora = False
    if "use_rslora" in kwargs:
        if not isinstance(kwargs["use_rslora"], bool):
            return None
        use_rslora = kwargs["use_rslora"]
    return {"alpha": float(alpha), "use_rslora": use_rslora}


def _alias_index(snapshot: BaseNormSnapshot) -> Dict[str, List[ProjectionNorm]]:
    """Captured stems grouped by their underscore form. Two stems can share one alias."""
    grouped: Dict[str, List[ProjectionNorm]] = {}
    for stem, record in snapshot.norms.items():
        grouped.setdefault(stem_alias(stem), []).append(record)
    return grouped


def _consider_record(record: ProjectionNorm, shape: Tuple[int, int], hits: List[ProjectionNorm]) -> None:
    if record.ambiguous or (record.out_features, record.in_features) == shape:
        hits.append(record)


def _lookup_projection(
    module: str,
    shape: Tuple[int, int],
    snapshot: BaseNormSnapshot,
    aliases: Mapping[str, Sequence[ProjectionNorm]],
) -> Optional[ProjectionNorm]:
    hits: List[ProjectionNorm] = []
    seen = set()
    for key in base_key_candidates(module):
        if not key.endswith(".weight"):
            continue
        stem = key[: -len(".weight")]
        if stem in seen:
            continue
        seen.add(stem)
        record = snapshot.norms.get(stem)
        if record is None:
            continue
        _consider_record(record, shape, hits)
    alias = underscore_module_alias(module)
    if alias is not None:
        for record in aliases.get(alias, ()):
            if id(record) in seen:
                continue
            seen.add(id(record))
            _consider_record(record, shape, hits)
    usable = [item for item in hits if not item.ambiguous]
    if len(hits) == 1 and len(usable) == 1:
        return usable[0]
    return None


def _recognized_projection(
    module: str,
    shape: Tuple[int, int],
    snapshot: BaseNormSnapshot,
    aliases: Mapping[str, Sequence[ProjectionNorm]],
) -> bool:
    for key in base_key_candidates(module):
        if not key.endswith(".weight"):
            continue
        record = snapshot.norms.get(key[: -len(".weight")])
        if record is None:
            continue
        if record.ambiguous or (record.out_features, record.in_features) == shape:
            return True
    alias = underscore_module_alias(module)
    if alias is None:
        return False
    for record in aliases.get(alias, ()):
        if record.ambiguous or (record.out_features, record.in_features) == shape:
            return True
    return False


def attach_cached_base(payload: dict, tensors: Mapping[str, torch.Tensor], snapshot: BaseNormSnapshot) -> dict:
    """Add ``relative_update`` and ``base_rms`` from norms captured at model load."""
    rows = payload["rows"]
    cols = payload["cols"]
    result = dict(payload)
    metrics = dict(payload["metrics"])
    result["metrics"] = metrics
    result["base"] = snapshot.as_meta()
    blank = _blank(rows, cols)
    if snapshot.error:
        metrics["relative_update"] = blank
        result["base_rms"] = blank
        result["base_error"] = snapshot.error
        return result
    grouped = _group_keys(list(tensors.keys()))
    _rows, _cols, cells = _ordered_modules(grouped)
    row_index = {row: index for index, row in enumerate(rows)}
    col_index = {col: index for index, col in enumerate(cols)}
    base_rms = _blank(rows, cols)
    relative = _blank(rows, cols)
    matched = 0
    recognized = 0
    aliases = _alias_index(snapshot)
    frobenius = metrics[METRIC_FROBENIUS]
    for (row, col), module in cells.items():
        parts = grouped[module]
        down = tensors[parts["down"]]
        up = tensors[parts["up"]]
        shape = (int(up.shape[0]), int(down.shape[1]))
        record = _lookup_projection(module, shape, snapshot, aliases)
        i = row_index[row]
        j = col_index[col]
        if record is None:
            if _recognized_projection(module, shape, snapshot, aliases):
                recognized += 1
            continue
        base_rms[i][j] = record.rms
        relative[i][j] = relative_percent(frobenius[i][j], record.frobenius)
        matched += 1
    metrics["relative_update"] = relative
    result["base_rms"] = base_rms
    result["base_error"] = None if matched or recognized else "No LoRA module matched a base weight"
    return result


def read_safetensors_header(path: str, max_header_bytes: int = _MAX_HEADER_BYTES) -> Optional[dict]:
    """Read the safetensors JSON header. Does not read tensor bytes."""
    try:
        with open(path, "rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                return None
            length = int.from_bytes(prefix, "little")
            if length <= 0 or length > max_header_bytes:
                return None
            raw = handle.read(length)
    except OSError:
        return None
    if len(raw) != length:
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def heatmap_id_from_header(header: Mapping[str, object]) -> Optional[str]:
    meta = header.get("__metadata__")
    if not isinstance(meta, Mapping):
        return None
    value = meta.get(HEATMAP_ID_KEY)
    if not isinstance(value, str) or _HEATMAP_ID_RE.fullmatch(value) is None:
        return None
    return value.lower()


def heatmap_sidecar_path(checkpoint_path: str, save_id: str) -> str:
    if _HEATMAP_ID_RE.fullmatch(save_id) is None:
        raise ValueError(f"invalid heatmap id {save_id}")
    return os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), HEATMAP_DIR, f"{save_id.lower()}.json")


def paired_heatmap_path(checkpoint_path: str) -> Optional[str]:
    if not os.path.isfile(checkpoint_path):
        return None
    header = read_safetensors_header(checkpoint_path)
    if header is None:
        return None
    save_id = heatmap_id_from_header(header)
    if save_id is None:
        return None
    return heatmap_sidecar_path(checkpoint_path, save_id)


def delete_paired_heatmap(checkpoint_path: str) -> None:
    """Remove the heatmap paired with ``checkpoint_path``. Missing files are ignored."""
    sidecar = paired_heatmap_path(checkpoint_path)
    if sidecar is not None and os.path.isfile(sidecar):
        os.remove(sidecar)


def _stringify_metadata(metadata: Optional[Mapping[str, object]], save_id: str) -> Dict[str, str]:
    source = OrderedDict() if metadata is None else OrderedDict(metadata)
    source[HEATMAP_ID_KEY] = save_id
    file_meta: Dict[str, str] = {}
    for key, value in source.items():
        file_meta[str(key)] = value if isinstance(value, str) else json.dumps(value)
    return file_meta


def _atomic_json(path: str, payload: dict) -> None:
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, allow_nan=False)
            handle.write("\n")
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _file_info(path: str) -> dict:
    return {
        "filename": os.path.basename(path),
        "path": os.path.abspath(path),
        "mtime_ms": int(os.path.getmtime(path) * 1000) if os.path.isfile(path) else 0,
    }


def build_heatmap_document(
    tensors: Mapping[str, torch.Tensor],
    metadata: Optional[dict],
    scale_spec: Optional[Mapping[str, object]],
    snapshot: BaseNormSnapshot,
    path: str,
    save_id: str,
) -> dict:
    """Sidecar body. Scoring failures become ``error`` and leave ``heatmap`` null."""
    try:
        scored = score_lora_tensors(tensors, scale_spec, metadata, **_file_info(path))
        heatmap = attach_cached_base(scored, tensors, snapshot)
        error = None
    except Exception as exc:
        # The checkpoint is already written. The sidecar keeps the scoring failure for the UI.
        heatmap = None
        error = str(exc)
    return {"schema": HEATMAP_SCHEMA, "checkpoint": {"save_id": save_id}, "heatmap": heatmap, "error": error}


def save_lora_checkpoint(
    state_dict: Mapping[str, torch.Tensor],
    path: str,
    metadata: Optional[Mapping[str, object]],
    network: object = None,
) -> str:
    """Write one LoRA safetensors file and its ``.heatmaps/<save-id>.json`` sidecar.

    The weights write raises on failure. A heatmap scoring or sidecar failure is logged
    and leaves the checkpoint in place.
    """
    from safetensors.torch import save_file

    from toolkit.print import print_acc

    save_id = uuid.uuid4().hex
    file_meta = _stringify_metadata(metadata, save_id)
    old_sidecar = paired_heatmap_path(path) if os.path.isfile(path) else None
    save_file(dict(state_dict), path, metadata=file_meta)
    try:
        snapshot = resolve_base_snapshot(network)
        document = build_heatmap_document(
            state_dict,
            file_meta,
            scale_spec_from_network(network),
            snapshot,
            path,
            save_id,
        )
        _atomic_json(heatmap_sidecar_path(path, save_id), document)
        if old_sidecar and old_sidecar != heatmap_sidecar_path(path, save_id) and os.path.isfile(old_sidecar):
            os.remove(old_sidecar)
    except (OSError, ValueError, TypeError) as exc:
        print_acc(f"Could not write LoRA heatmap for {path}: {exc}")
    return save_id


def _usage() -> None:
    print(
        "usage: python toolkit/lora_heatmap.py <file.safetensors> [--scale-json <json>]\n"
        "       python toolkit/lora_heatmap.py --base-norms <file.safetensors> <spec-json>",
        file=sys.stderr,
    )


def _main_score(args: Sequence[str]) -> int:
    file_path = None
    scale_json = None
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--scale-json":
            if scale_json is not None or index + 1 >= len(args):
                _usage()
                return 2
            scale_json = args[index + 1]
            index += 2
            continue
        if token.startswith("--") or file_path is not None:
            _usage()
            return 2
        file_path = token
        index += 1
    if file_path is None:
        _usage()
        return 2
    try:
        spec = None if scale_json is None else json.loads(scale_json)
        if spec is not None and not isinstance(spec, dict):
            raise ValueError("scale spec must be an object")
        payload = compute_lora_heatmap(file_path, spec)
    except (UnsupportedLoRAFormat, ValueError, FileNotFoundError, OSError, SafetensorError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    json.dump(payload, sys.stdout)
    sys.stdout.write("\n")
    return 0


def _main_base_norms(args: Sequence[str]) -> int:
    if len(args) != 2:
        _usage()
        return 2
    try:
        spec = json.loads(args[1])
        if not isinstance(spec, dict):
            raise ValueError("base spec must be an object")
        payload = compute_base_norms(args[0], spec)
    except (UnsupportedLoRAFormat, ValueError, FileNotFoundError, OSError, SafetensorError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    json.dump(payload, sys.stdout)
    sys.stdout.write("\n")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--base-norms":
        return _main_base_norms(args[1:])
    return _main_score(args)


if __name__ == "__main__":
    sys.exit(main())
