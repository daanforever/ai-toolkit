# One-shot LoRA B reset for a util-ui command. Does not update Stable-LoRA flags.

import json
from pathlib import Path

import torch

from extensions_built_in.diffusion_models.z_image_diffsynth.stable_lora import (
    setup_stable_lora,
)

RESET_ACTION = "reset_lora"
ACTIONS_PATH = Path(__file__).with_name("actions.json")

_SKIP_LOGS = {
    "peft_dora": "[zimage_diffsynth] lora_reset skipped: peft_dora",
    "no_pairs": "[zimage_diffsynth] lora_reset skipped: no LoRA A/B pairs",
}


def load_actions() -> list:
    """Return the button list the Next route reads from ``actions.json``."""
    loaded = json.loads(ACTIONS_PATH.read_text(encoding="utf-8"))
    if not isinstance(loaded, list):
        raise ValueError(
            f"util-ui actions.json must be a list, got {type(loaded).__name__}"
        )
    return loaded


def reset_log(pair_count: int) -> str:
    return f"[zimage_diffsynth] lora_reset pairs={pair_count}"


def reset_lora_b(network) -> str:
    """Set every current pair's B to zero. Return the log line.

    ``pair.stable`` on the pairs this call builds is left at its default.
    Caller-owned pair objects are not updated. ``stable_lora.pt`` and optimizer
    state are not read or written. A is not written.
    """
    setup = setup_stable_lora(network)
    if setup.skip_reason is not None:
        try:
            return _SKIP_LOGS[setup.skip_reason]
        except KeyError as exc:
            raise ValueError(
                f"unknown util-ui skip reason: {setup.skip_reason}"
            ) from exc
    with torch.no_grad():
        for pair in setup.pairs:
            pair.B.zero_()
    return reset_log(len(setup.pairs))
