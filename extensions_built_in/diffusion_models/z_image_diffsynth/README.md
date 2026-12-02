# Z-Image DiffSynth adapter (`zimage_diffsynth`)

## Flags: `use_diffsynth_training_loop`, `use_diffsynth_prompt_encoding`, and `use_dynamic_shifting`

- **Training loop:** `model.model_kwargs["use_diffsynth_training_loop"]` (default `true` if omitted).
- **Dynamic time shifting:** `model.model_kwargs["use_dynamic_shifting"]` (default `false` if omitted). When `true`, uses Flux-style resolution-dependent `mu` + exponential `time_shift` (as in diffusers `ZImagePipeline`). Requires **`use_diffsynth_training_loop: false`** and **`train.timestep_type: shift`** (or `flux_shift`). Ignored when DiffSynth training loop is enabled.
- **Prompt encoding:** `model.model_kwargs["use_diffsynth_prompt_encoding"]` — if omitted, inherits `use_diffsynth_training_loop`.
  - `true`: literal `<|im_start|>user…` chain (`encode_prompt_diffsynth_literal_t2i`, DiffSynth T2I).
  - `false`: toolkit chat template (`encode_prompt`).
  - Example: `use_diffsynth_training_loop: false` with `use_diffsynth_prompt_encoding: true` keeps toolkit loss / SNR / scheduler but DiffSynth literal prompts.

## `model.model_kwargs.loader`

- **`loader`**: `auto` (default) | `diffusers` | `diffsynth`. Applies to **both** the main train transformer and the optional sampling transformer.
  - `auto`: try Diffusers `ZImageTransformer2DModel` (shard loader); on failure fall back to DiffSynth `ZImageDiT`.
  - `diffusers`: Diffusers only; raise on failure.
  - `diffsynth`: DiffSynth `ZImageDiT` only.
- Diffusers main uses the official train forward (`list` of CFHW latents, `t=(1000-t)/1000`, negate pred). DiffSynth main keeps `model_fn_z_image_turbo`.

## Pad-to-square (letterbox) batches

- For **`arch: zimage_diffsynth`**, letterbox pad-to-square is the capability default: each sample is fit inside `R×R` (`scale = min(R/w, R/h)`) and padded (not cropped).
- **Active only when `batch_size > 1`.** With `batch_size: 1`, normal AR bucketing is used (no letterbox, no geometric validity mask). Runtime UI/DB batch size changes rebuild geometry accordingly.
- When active: one square bucket per resolution-split dataset so larger batches can fill; a binary **geometric validity mask** (content=1, pad=0) is generated. User/alpha masks are multiplied with it for **loss**; attention uses only the geometric mask.
- Fully padded DiT patches (`patch_size=2`) are excluded from attention via an extension-local adapter (DiffSynth and Diffusers). The DiffSynth-Studio submodule and `site-packages` are not modified.
- **Latent cache:** pad mode adds `pad_to_square` / `pad_x` / `pad_y` / content size to the cache key. Starting at `batch_size: 1` with `cache_latents_to_disk` does **not** create pad caches; raising batch size at runtime rebuilds geometry and **creates** the missing pad latents on disk.

## `use_diffsynth_training_loop`

- **Source of truth:** `model.model_kwargs["use_diffsynth_training_loop"]` (default `true` if omitted).
- **`ZImageDiffSynthTrainer`** copies the same boolean to `trainer.use_diffsynth_training_loop` at init (for tests and logging). **`TrainConfig` is not extended.**
- **`true` (DiffSynth mode):**
  - Prompt encoding for train / preview / cache: literal `<|im_start|>user…` chain as in DiffSynth `encode_prompt_omni` with no `edit_image` (see `diffsynth_training.encode_prompt_diffsynth_literal_t2i`).
  - Flow MSE aggregation matches **FlowMatchSFTLoss** scaling for the usual case: per-sample `timestep_weight * mean_spatial((pred - target)² × mask)` (see `diffsynth_training.aggregate_flow_matching_mse_diffsynth`).
  - **`linear_timesteps` is forced to `true`** on the trainer so `get_weights_for_timesteps` uses DiffSynth `linear_timesteps_weights` (same family as `FlowMatchScheduler.training_weight`). If you need full manual control of toolkit timestep weighting, set **`use_diffsynth_training_loop: false`**.
- **`false` (toolkit loop):** generic `prompt_encoding.encode_prompt` (chat template), standard `SDTrainer` MSE path with your YAML `timestep_type` / `content_or_style` / SNR settings; trainer sets `noise_scheduler: flowmatch` string for the batch processor.

### Example: dynamic time shifting (toolkit loop)

```yaml
process:
  - type: z_image_diffsynth_trainer
    train:
      noise_scheduler: flowmatch
      prediction_type: flowmatch
      timestep_type: shift
    model:
      arch: zimage_diffsynth
      model_kwargs:
        use_diffsynth_training_loop: false
        use_dynamic_shifting: true
```

Default `use_dynamic_shifting: false` keeps current behaviour: DiffSynth static `shift=3` in DiffSynth loop, static shift in toolkit loop.

### Example: Turbo-t prior (`timestep_type: turbo_prior`)

Train-time `t` is sampled from the official 8-NFE Turbo grid (static `shift=3`) with Voronoi jitter, via `TimestepSampler` (toolkit loop). Boolean `train.turbo_teacher_weight`:

| Mode | Behavior |
| --- | --- |
| `false` (default) | FM on base Z-Image + LoRA, turbo_prior t-grid; Turbo on CPU |
| `true` | Train LoRA on Turbo DiT only; one DiT on GPU; no MSE teacher |

Runtime toggle swaps residency (`apply_turbo_teacher_mode`). When `true`, this is direct LoRA on distilled Turbo — not “train base, infer Turbo”. Full recipe: `README.turbo.md` and `config/examples/train_lora_zimage_diffsynth_turbo_prior.yaml`.

**Raise contract** (hard fail, not warn/coerce):

- `use_diffsynth_training_loop: true`
- `use_diffsynth_prompt_encoding: false` (explicit)
- `use_dynamic_shifting: true`
- `content_or_style: gaussian` or `gaussian_bimodal`
- `turbo_slot_weighting` present and not `dsigma` — omit the key (no A/B). dsigma is the base for content/style; `content` flips it; `balanced` is uniform over slots; `style` keeps last-heavy
- with `turbo_teacher_weight: true`: also requires `timestep_type: turbo_prior`, `use_diffsynth_training_loop: false`, and a loaded sampling DiT

Jitter anneals from `turbo_t_jitter` (default `0.5`) to `turbo_t_jitter_end` (default `0`) over training steps. Optional: `turbo_prior_steps` (default 8).

```yaml
process:
  - type: z_image_diffsynth_trainer
    train:
      noise_scheduler: flowmatch
      prediction_type: flowmatch
      timestep_type: turbo_prior
      turbo_t_jitter: 0.5
      turbo_t_jitter_end: 0
      turbo_teacher_weight: false  # true = train LoRA on Turbo DiT
      # content = reverse dsigma (composition); style = dsigma (last-heavy); balanced = uniform over slots
      content_or_style: balanced
      timestep_weighting: none
      min_snr_gamma: 0
    model:
      name_or_path: Tongyi-MAI/Z-Image
      sampling_name_or_path: Tongyi-MAI/Z-Image-Turbo
      arch: zimage_diffsynth
      model_kwargs:
        use_diffsynth_training_loop: false
        use_diffsynth_prompt_encoding: true
        use_dynamic_shifting: false
    sample:
      sample_steps: 8
      guidance_scale: 0
```

## Checklist vs DiffSynth `Z-Image.sh`

When aligning a job with [DiffSynth-Studio/examples](DiffSynth-Studio/examples/z_image/model_training/lora/Z-Image.sh), compare at least:

- Learning rate, epochs / dataset repeats, resolution / `max_pixels` (toolkit: pad-to-square `R×R` buckets; raise `batch_size` freely).
- `use_diffsynth_training_loop: true` and the forced `linear_timesteps` behaviour above.
- Latent caching: same VAE / latent layout as Z-Image training expects; invalidate cache when switching to pad-to-square.
- Optimizer and batch size (toolkit `train` section vs script).
  - Local toolkit Adafactor: `optimizer: "adafactor"`. Optional Gaussian per-layer LR: see below. Stock configs leave it **off**.
  - Stock HF Adafactor: `optimizer: "hfadafactor"` — use nonzero `lr` with `relative_step: false` (manual), or `lr: 0` / `null` for paper relative schedule (`relative_step: true`). HF path does not support `scale_lr_*`.

## Adafactor Gaussian LR by layer index

Local toolkit Adafactor (`optimizer: "adafactor"`) can scale **LR only** by a truncated Gaussian over LoRA param-group `index`. Weight decay stays the same for every group.

Z-Image groups LoRA by DiT block (`name` = `layers_N`, `noise_refiner_N`, `context_refiner_N`, plus `*_magnitude` / `other`). **`index` is set only on `layers_*`** (typically `0..29`). Refiners, magnitude groups, and `other` keep the unscaled LR.

| Key | Role |
| --- | --- |
| `scale_lr_by_index` | Enable. Default `false`. `true` without valid `mean`/`std` raises `ValueError` (job will not start). |
| `scale_lr_mean` | Peak in **layer-index** space (e.g. `15` ≈ middle of 30 layers). Required when enabled. No numeric default. |
| `scale_lr_std` | Width on the **normalized** `[0, 1]` axis. Finite and `> 0`. Required when enabled. No numeric default. |
| `scale_lr_mask` | Optional case-sensitive substring **OR** on `group["name"]`. Omit / `[]` / `null` = all indexed groups. No match is not an error (those groups keep original LR). `max_index` is still taken from **all** indexed groups before the mask. |

Weights are a truncated-normal PDF on `[0, 1]`, divided by the max so the peak is 1. Runtime UI can change mean/std/mask (`set_scale_lr_config`) then toggle the flag.

```yaml
train:
  optimizer: "adafactor"
  optimizer_params:
    scale_lr_by_index: true
    scale_lr_mean: 15
    scale_lr_std: 0.25
    scale_lr_mask:
      - layers
```

## `stable_lora_shrink`

Percent subtracted from LoRA A (`lora_down` / `lora_A`) before each optimizer step. `network.network_kwargs.stable_lora_shrink` (default `0.1` when the key is omitted, so `A` is multiplied by `0.999`). `0` turns it off. Values outside `[0, 100)` raise `ValueError`.

Shrinkage stops for a pair once `rms(A) <= rms(B)`. B is not modified. The check runs on the first optimizer step and then every 10 steps, so a pair can shrink a few steps past the threshold. Stable flags are saved to `stable_lora.pt` next to `optimizer.pt` and restored on resume. `peft_dora` is skipped. fp32 weights are scaled in place. Any other dtype is scaled in fp32 and written back with stochastic rounding, which requires CUDA.

This default is on for existing configs that do not set the key. Set `0` to keep the previous update. Contract and logs: `docs/stable-LoRA/README.md`.

## `use_rslora`

`network.network_kwargs.use_rslora` (default `false` when the key is omitted). `true` multiplies the LoRA branch by `alpha / sqrt(rank)` instead of `alpha / rank`.

Supported types: `lora`, `peft`, `peft_dora`. The value must be a bool. `lokr`, `lorm`, and native `dora` raise `ValueError` when the flag is `true`.

`linear_alpha: 0` still means "alpha equals rank". With rsLoRA the multiplier is then `sqrt(rank)`, the same rule PEFT uses.

Native `lora` writes an effective alpha into the file: `alpha * sqrt(rank)` with the flag, otherwise `alpha`. A loader that does `saved_alpha / rank` recovers the training multiplier. The buffer is float32 in both modes; without the flag the stored number is the same as before. After a checkpoint load, config `linear_alpha` is written back onto the modules, so an older file that stored the plain alpha does not leave the scale and the buffer out of agreement.

Runtime `linear_alpha` from the UI uses the same formula on every live native LoRA network, including the sampling network. `peft` and `peft_dora` still reject that update.

PEFT keeps the multiplier inside the adapter (`lora_alpha / sqrt(r)`). It does not write `alpha` into the saved file, so an external loader applies scale 1. That is the same limitation as PEFT with `alpha` different from rank.

`stable_lora_shrink` only changes A and B, so it can stay on together with rsLoRA. The flag changes the effective step size, so `learning_rate` has to be chosen again.

## Tests

- `test_scheduler_dynamic_shifting.py` — `use_dynamic_shifting` scheduler config and per-resolution timesteps.
- `test_diffsynth_training.py` — loss scale, timestep single-application, config reader.
- `test_snr_weighting.py` — SNR / `min_snr_gamma` for toolkit loop (`use_diffsynth_training_loop: false`).
- `test_smoke.py` step 4d — SNR API guard for default DiffSynth adapter (`compute_snr`; SNR disabled in default training).
- `test_smoke.py` step 7a — trainer flags and `linear_timesteps`.
- `test_safe_module_to_device.py` — quanto float8 `safe_module_to_device` payload move and LoRA parameter identity (CUDA).
- `test_spatial_attention.py` — pad validity → patch masks, adapter attn_mask, batch plumbing.
- `testing/test_pad_to_square.py` — letterbox geometry, validity/loss masks, latent cache keys.
- `testing/test_gaussian_full.py` — regression with `use_diffsynth_training_loop: false` (toolkit gaussian path).
- `test_lora_param_groups.py` — LoRA block groups (`layers_N` + `index`; refiners unindexed).
- `test_stable_lora.py` — Stable-LoRA pairs, fp32/bf16 shrink, stop condition, resume flags, hook placement.
- `test_rslora.py` — `use_rslora` scale for `lora`, `peft`, and `peft_dora`, saved alpha, runtime `linear_alpha`, save/load.
