# LoRA heatmap

A Heatmap Graph tab on `/jobs/:id` (`JobHeatmapGraph`). Refresh calls `GET /api/jobs/:id/heatmap`. The route picks the newest `.safetensors` in the job folder and runs `toolkit/lora_heatmap.py` with the project venv. When the job config names a supported base checkpoint, a second run reads that checkpoint's weight norms. Each run prints one JSON object. The tab draws the merged result. Nothing is fetched until Refresh.

Dev server, from `ui/`: `npx next dev --port 3000`.

Every plan based on this file must start with a first item that requires reading this file (`docs/heatmap/README.md`) before any other step.

## File schema

Purpose: the single handoff document for continuing work on the LoRA heatmap. A reader must be able to resume work from this file alone.

Rules:

- Only facts that affect continuing the work: behavior, contracts, limits, open tasks, verified results, reusable artifacts. No background, motivation, history, or filler.
- Short declarative sentences. Bullets and tables over prose. No duplicated facts: each fact lives in exactly one section.
- Keep it current: when behavior changes, edit the existing entry. Remove entries that are no longer true. Do not append change logs.
- Every clarification is a contract in this file: a question the agent asked together with its answer, and every decision. Write it into the section the fact belongs to.
- Do not rename, reorder, or add top-level sections. Do not change the numbering.

Structure (top to bottom):

| Section                      | Contains                                                                                                              | Does not contain                          |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- |
| Intro (above)                | What the feature is, data flow in 2-3 sentences, dev server command, the plan rule                                    | Details covered below                     |
| `## 1. Done`                 | Implemented behavior as a contract. Subsections: `Tab`, `Grid`, `Help`, `API: GET /api/jobs/:id/heatmap`, `Scorer`    | Plans, limitations, test steps            |
| `## 2. To do`                | Unimplemented items, one bullet each, one line                                                                        | Done items, ideas without a concrete task |
| `## 3. Notes for continuing` | Subsections: `Limits` (accepted constraints), `Known issue` (confirmed defects with exact error text), `Testing`      | Behavior already described in `1. Done`   |

Artifacts (commands, URLs, exact error strings, file paths, sample values) go inline in the section they belong to, in backticks. When an item moves from `2. To do` to done, delete it there and describe it in `1. Done`.

## 1. Done

### Tab

- Page key `heatmap`, label `Heatmap Graph`, placed after `Loss Graph` in `ui/src/app/jobs/[jobID]/page.tsx`. `mainCss` is `pt-24`. The card heading is `Heatmap graph`.
- Opening the tab does not request `/heatmap`. Header status is `Press Refresh`. The body says `Press Refresh to read the latest saved LoRA.`
- `Refresh` calls `GET /api/jobs/${job.id}/heatmap`. The button is disabled while status is `loading`. Header status is `Loading...`. The body says `Loading heatmap...` and the previous grid is hidden. The previous payload stays until the request finishes.
- Changing `job.id` resets to idle and drops the payload.
- A failed request clears the payload. Header status is `Error`. The body shows `response.data.error` when that field is a string, otherwise the axios message, otherwise `Failed to load heatmap`.
- `available: false` keeps status success. Header status is `No saved LoRA yet`. The body says `No saved LoRA yet.`
- `available: true` without `rows`, `cols`, or the selected metric leaves the header at `Press Refresh` and shows `Heatmap response is missing {metric}.`

### Grid

- Default metric is `frobenius`. The toggles are `||ΔW||_F`, `Relative update (%)`, `||B|| / ||A||`, `stable rank`, `effective rank`, mapped to `frobenius`, `relative_update`, `balance`, `stable_rank`, `effective_rank`. Switching metrics does not call Refresh.
- Drawn rows are the payload `cols` top to bottom. Drawn columns are the payload `rows` left to right. Column headers are vertical and grow with the layer id. The type-name column and the corner cell are `sticky left-0` with the card background. The header text is `{cols} × {rows}`. The grid scrolls inside `max-h-[36rem]`. Cell size is fixed (`1.5rem` by `h-5`).
- Color is linear from the min to the max of the finite numbers in the selected metric. `null` is an empty cell (`n/a`), not the low end of the scale. When min equals max, every finite cell uses the high color.
- The scale card shows that min and max, or `No values yet.` when the metric has no finite number. `relative_update` appends `%` to the scale numbers and to the cell value. `0` is shown as `0`, including `0%`. Under the scale: `{filename}`, `step {step}` when `step` is not `null`, and `mtime_ms` via `toLocaleString()`. `epoch` is not shown. When `base.path` is set, the next line is `Base: {path}`. When `base.verified_snapshot` is false, that line also says `configured base, not a verified historical snapshot`. `base_error` is amber text under those lines. It does not change the header status.
- Hover sets a fixed tooltip and the cell `title` to `{row} · {col}: {formatted}` or `{row} · {col}: n/a`. When that cell's `base_rms` is finite, the text continues ` · Base RMS {formatted}`.

### Help

- The help card is under the controls and is visible before Refresh. Heading `What this map shows` is always the three paragraphs in `SHARED_HELP`. The second heading is the selected metric label. Changing the toggle replaces only that metric's paragraphs and its `What to do:` list.
- Shared text: a snapshot of the newest saved file, not a chart over steps. Columns are blocks (ordered by block name, then index). Rows are module types named after the file keys: `q`, `k`, `v`, `out` are the attention query, key, value, output projections; `w1`, `w2`, `w3` are the feed-forward projections.
- Color is linear from the smallest to the largest value on the map and compares cells only with each other. Brightness is relative size, not quality. A single color means the values are close; the scale numbers say whether they are small or large.
- An empty cell: the module is absent in that block, or, for the ratio and the ranks, its up or down matrix is all zeros (usually at the start of training). For relative update, empty also means the original weight could not be used. A real zero update is shown as `0`.
- `||ΔW||_F` is the Frobenius norm of `ΔW = (alpha / rank) · up · down`: the absolute magnitude of the update in that module. It is not divided by the original weight norm, so the same value in two modules is not the same relative change. Matrices with more entries tend to have larger norms. A few cells much larger than the rest took most of the update: leave them if the samples look right; if the change shows up in the wrong place, train fewer steps or lower the learning rate. Scale values still close to zero late: train longer or raise the learning rate. Scale values large and samples look like copies of the training images: stop earlier or lower the learning rate. The colors cannot say that.
- `Relative update (%)` is `100 × ||ΔW||_F / ||W₀||_F`. `W₀` is the original projection this LoRA adds to, read from the base checkpoint before quantization or adapters. The percentage compares weight norms. It is not the change in the model output and it is not a recommended learning rate. The same percentage is the same fraction of each projection's weight norm. Color still only compares cells on this map. The tooltip shows base RMS, `||W₀||_F / sqrt(numel(W₀))`. Empty: the original weight was missing, ambiguous, the wrong shape, non-finite, or effectively zero, or the update scale is unknown. Zero: the update norm is zero and the original weight was read. A larger percentage is not automatically too high. Compare one module type across blocks and compare saves before changing a learning rate. A cell that stays far above the others is a candidate for a lower rate. One that stays near zero is a candidate for a higher rate. Check a candidate with a short A/B run at the new rate, using the same prompts and seeds. If the note under the scale says the base was not read, the percentages are unavailable and the other metrics still describe the LoRA file.
- `||B|| / ||A||` is `||up||_F / ||down||_F`. Down (A) starts random, up (B) starts at zero. It is not a measure of update strength: rescaling A and B in opposite directions leaves `ΔW` unchanged, so the ratio also reflects initialization and the per-factor learning rates. No single correct value. Close to zero across the map late: train longer, or give up a higher learning rate than down (LoRA+). A few cells far above the rest, with over-saturated or unstable samples: lower the learning rate. A uniformly higher ratio is not a problem by itself. Empty at the start: keep training. Empty late: up or down is all zeros in that module.
- `stable rank` is `||ΔW||_F² / σ_max²`, between 1 and the LoRA rank, invariant to rescaling `ΔW`, a smooth lower bound on the true rank. Near 1: almost all of the update lies along the top singular direction. Decrease the rank to make a smaller adapter. A low value is not a failed run. Most trained LoRAs use only a fraction of the rank. Near the rank: the update is spread evenly across all directions. Increase the rank only if samples still miss detail. A high value is not better by itself, and a higher rank does not always learn more. One snapshot does not show how the value changed during training.
- `effective rank` is `exp(H)`, `H` the entropy of `p_i = σ_i / Σσ_j` (Roy and Vetterli), between 1 and the LoRA rank, invariant to rescaling `ΔW`. Stable rank is dominated by the top direction. Effective rank uses the whole spectrum, so it is usually higher. Near 1: decrease the rank. Near the rank while stable rank is also high: the rank is fully used; increase it only if samples still miss detail. High while stable rank stays near 1: one direction holds almost all of the update; decrease the rank. The weaker directions are not a reason to add rank.

### API: `GET /api/jobs/:id/heatmap`

`runtime` is `nodejs`. `maxDuration` is 60. No query parameters.

Success body is the scorer JSON plus `available: true`, `metrics.relative_update`, `base_rms`, `base`, and `base_error`. The scorer object is `{ file, rows, cols, metrics }`. `file` is `{ filename, path, mtime_ms, step, epoch }`. `step` and `epoch` come from safetensors metadata `training_info` (`{"step", "epoch"}`) and are `null` when that key is absent. `metrics` has `frobenius`, `balance`, `stable_rank`, `effective_rank`, each a `rows` by `cols` matrix of number or `null`. The route adds `relative_update` in the same shape. `base_rms` is the same shape and is not a toggle. `base` is `{ reference, path, source, config_source, pinned, verified_snapshot }` or `null`. `source` is `name_or_path` or `sampling_name_or_path`. `config_source` is `yaml` or `database`. `relative_update` is `100 × frobenius / ||W₀||_F`. It is `0` when frobenius is `0` and `||W₀||_F > 1e-12`. It is `null` when frobenius is `null`, the base norm is `null`, or the base norm is at or below `1e-12`.

The file is the `.safetensors` file directly in `{trainingFolder}/{job.name}` with the greatest `mtimeMs`. Name order is not used. Equal mtime keeps the first name `readdir` returned. A missing folder, a folder with no such file, or a directory whose name ends in `.safetensors` is `{ available: false }` with status 200.

The score child is `resolveVenvPython(TOOLKIT_ROOT)` plus `toolkit/lora_heatmap.py`, the absolute file path, and `--scale-json {json}` when the config has a usable scale. `cwd` is `TOOLKIT_ROOT`. `CUDA_VISIBLE_DEVICES` is `-1`. `PYTHONIOENCODING` is `utf-8`. `resolveVenvPython` uses `.venv`, then `venv`, then `python` on `PATH`. Windows binaries are `Scripts/python.exe`. Unix binaries are `bin/python`. The same helper launches training from `ui/cron/actions/startJob.ts`. The scale object is `{ alpha, use_rslora }` from `network.linear_alpha` and `network.network_kwargs.use_rslora` when `network.type` is `lora` or `peft`, alpha is a finite number `>= 0`, and `use_rslora` is absent or a boolean. A missing flag is false. Any other type or a non-boolean flag omits the scale.

The score child is killed after 60000 ms. Stdout must be one JSON object. Non-zero exit uses trimmed stderr. That failure is HTTP 500. A base failure is not.

Base selection uses `loadJobConfig`: `config.yaml` in the job folder wins over `Job.job_config`. `turbo_teacher_weight: true` with `turbo_lora` not true selects `model.sampling_name_or_path`. Otherwise the route selects `model.name_or_path`. `turbo_teacher_weight: true` together with `turbo_lora: true` is ambiguous and sets `base_error` without a second child. A non-boolean value for either flag does the same. `arch` must be `zimage` or `zimage_diffsynth`. `assistant_lora_path`, `accuracy_recovery_adapter`, or a `qtype` containing `|` sets `base_error` and skips the base read. `model.revision`, when a non-empty string, is passed through and `pinned` is true. `verified_snapshot` is true only when the config source is `yaml` and the reference is pinned or a local path. An unpinned Hub id is the configured base, not a verified historical snapshot. The route does not download.

The base child is the same script with `--base-norms`, the LoRA path, and `{ reference, revision, arch }`. It starts only when the score succeeded and at least 1000 ms remains of `60000 - elapsed - 2000`. Its own timeout is that remainder. Timeout, non-zero exit, or a base error string still returns the score with status 200. `base_error` is the message. Both new matrices are `null`. `no time left to read base weights` is the message when the remainder is below 1000 ms.

Errors (JSON `{ error }`):

| Status | Message                                              | Cause                                                                 |
| ------ | ---------------------------------------------------- | --------------------------------------------------------------------- |
| 404    | `Job not found`                                      | no row in `Job`                                                       |
| 500    | `lora_heatmap.py not found at {path}`                | script missing under `TOOLKIT_ROOT`                                  |
| 500    | `heatmap timed out after 60000ms`                    | child still running at 60s                                            |
| 500    | stderr text                                          | child exit code is not 0                                              |
| 500    | `heatmap exited with code {code}`                    | non-zero exit and empty stderr                                        |
| 500    | `heatmap returned invalid JSON: {message}`           | stdout is not JSON                                                    |
| 500    | `heatmap returned a non-object JSON value`           | JSON is `null` or an array                                            |
| 500    | spawn `error.message`                                | python failed to start                                                |

### Scorer

- CLI score: `python toolkit/lora_heatmap.py <file.safetensors> [--scale-json <json>]`. CLI base norms: `python toolkit/lora_heatmap.py --base-norms <file.safetensors> <spec-json>`. Exit 0 prints JSON and a newline on stdout. Exit 2 prints both usage lines on stderr. Exit 1 prints the exception message on stderr. Matplotlib is not imported. One-argument score output does not include `relative_update` or `base_rms`.
- Keys: `{prefix}.lora_down.weight` or `{prefix}.lora_A.weight` shaped `(rank, in)`, `{prefix}.lora_up.weight` or `{prefix}.lora_B.weight` shaped `(out, rank)`, optional scalar `{prefix}.alpha`. `A` is down and `B` is up. Other keys are ignored. A module with both spellings raises `conflicting LoRA factor names for {module}`. Computation is fp32 on CPU. Serialized `scale` is `alpha / rank`. Missing alpha and alpha `0` on a down/up module use `scale` 1. An A/B module with serialized alpha uses that same rule. An A/B module without alpha uses the scale spec: alpha `0` means alpha = rank, then `alpha / sqrt(rank)` when `use_rslora` is true and `alpha / rank` otherwise. Without a spec, its `frobenius` is `null` and the scale-independent metrics remain.
- `frobenius` is `scale * ||up @ down||_F` from the `rank x rank` Gram matrices. `balance` is `||up||_F / ||down||_F`. `stable_rank` is `||dW||_F^2 / ||dW||_2^2`. `effective_rank` is `exp(entropy)` of the singular values, with `p_i = sigma_i / sum(sigma)`. Singular values come from a reduced QR of `down.T` and `up`, then an SVD of the `rank x rank` core, when both `in` and `out` are at least `rank`. Otherwise they come from `svdvals(up @ down)`.
- `||down||_F` or `||up||_F` at or below `1e-12` sets `balance`, `stable_rank`, and `effective_rank` to `null`. `frobenius` stays a number (`0` when the product is zero). A negative Gram product within `1e-5` of `trace(down) + trace(up) + 1` is clamped to `0`. A larger negative value raises `negative Frobenius energy {fro2}`. Rank metrics use the singular values of `up @ down`, so `scale` cancels.
- The earliest `single_transformer_blocks`, `transformer_blocks`, `double_blocks`, `single_blocks`, `context_refiner`, `noise_refiner`, `layers`, `blocks`, `layer`, or `block` index becomes the row id (`layers_0`, `noise_refiner_1`). Longer names are tried before shorter ones, so `blocks` does not take `double_blocks`. The remainder, with `.` turned into `_`, is the column. An empty remainder is the column `weight`. No such index uses row `other`. Rows with an index sort by block name then index; `other` is last. Columns sort alphabetically. A module present in only some rows is `null` in the others.
- `LyCORIS/LoKr weights are not supported (found {key}). Expected lora_down/lora_up.`
- `DoRA weights are not supported (found {key}). Expected lora_down/lora_up or lora_A/lora_B weights.` A `lora_magnitude` key or a key ending in `.magnitude` is DoRA. LoKr is reported first.
- `PEFT lora_A/lora_B weights are not supported (found {key}). Expected lora_A.weight/lora_B.weight.` This is only for A/B keys that are not the `.weight` matrices.
- `No lora_down.weight or lora_A.weight tensors found. Expected a LoRA safetensors file.`
- Base norms read `W₀` without building `ΔW`. Dotted prefixes strip `base_model.model.`, `lora_transformer.`, `diffusion_model.`, `transformer.`, and `._inner_dit.` or a leading `_inner_dit.`. The candidate keys are the stripped stem and the original stem, each plus `.weight`. A prefix with no `.`, or one that still starts with `lora_`, has no candidate. A match must be the only candidate with shape `(out, in)` and dtype `F64`, `F32`, `F16`, or `BF16`, and every value must be finite. `base_norm` is the fp32 sum-of-squares norm. `base_rms` is that norm divided by `sqrt(numel)`. Zero and non-finite weights leave `base_norm` `null` only for the non-finite case; a zero tensor is `0`. More than one shape-compatible candidate leaves the cell null. `F8` dtype raises `quantized base weights are not supported ({dtype})`. The checkpoint root is `{reference}/transformer` when that directory exists, otherwise `{reference}`. The layout is `diffusion_pytorch_model.safetensors.index.json` plus local shard names, or one `diffusion_pytorch_model.safetensors`. A Hub id uses `snapshot_download` with `local_files_only=True` and the recorded revision. A missing local path, uncached Hub id, bad index, missing shard, or unsupported arch sets `base_error` and returns null matrices with the LoRA `rows` and `cols`. `No LoRA module matched a base weight` means every cell missed. `base_path` is the resolved model directory when the directory was opened.
- `non-matrix LoRA weights down={shape} up={shape}. Conv LoRA is not supported.`
- Also exit 1: a missing file, a corrupt safetensors file, alpha that is not a scalar, rank mismatch, a module missing up or down, a duplicate tensor, two modules mapped to the same cell, `training_info` that is not JSON or not an object.

## 2. To do

## 3. Notes for continuing

### Limits

- Only files directly in the job folder are considered. Checkpoints in a subdirectory are ignored.
- Relative update reads only `zimage` and `zimage_diffsynth` Diffusers checkpoints that are already on disk or in the local Hugging Face cache. It does not download, instantiate the model, or read quantized, assistant-LoRA, or accuracy-recovery weights. Underscore LoRA names are not mapped back to checkpoint keys.
- Conv LoRA, DoRA, and LyCORIS/LoKr are rejected. `lora_A.weight` / `lora_B.weight` are scored as down/up. Any other key is skipped, and the factor pair is still scored.
- One snapshot. The help text does not know whether a number rose or fell across saves.
- `resolveVenvPython` checks that the `.venv` or `venv` directory exists, not that the interpreter file exists.
- Two Refresh clicks before the button re-renders can start two python processes. The later response replaces the earlier one.
- The help copy is fixed English in `JobHeatmapGraph.tsx`. It is not loaded from this file.

### Known issue

- None.

### Testing

- `venv\Scripts\python.exe -m pytest testing/test_lora_heatmap.py`: 24 passed. Synthetic LoRA against `scale * ||up @ down||_F` and the singular values of that product. Cases: bf16, `in` or `out` below rank, zero up (`null` balance and ranks), missing alpha, alpha `0`, no layer index (row `other`), z-image block names including `noise_refiner` and dotted `diffusion_model.layers.N`, A/B parity with serialized alpha, configured A/B scale, rsLoRA `alpha / sqrt(rank)`, unknown A/B scale (`frobenius` null), down/up ignoring a scale spec, conflicting factor names, DoRA, non-weight `lora_A`, LoKr, conv weights, CLI exit 0/1/2, corrupt bytes, single-file and indexed-shard base norms, bf16 base, zero update, zero base, underscore names, wrong shape, ambiguous keys, non-finite base, float8 base, missing path.
- `temp/flower.safetensors` (present, gitignored): 30 rows `layers_0`..`layers_29`, 7 columns `attention_to_k`, `attention_to_out_0`, `attention_to_q`, `attention_to_v`, `feed_forward_w1`, `feed_forward_w2`, `feed_forward_w3`, `file.step` 10, rank 16, no nulls. `frobenius` 0.0342..0.0754, `balance` 0.000256..0.000562, `stable_rank` 1.37..6.71, `effective_rank` 7.08..15.53. In-process score about 0.25 s. `npm test` integration through `runLoraHeatmap` about 1.8 s. Artifacts: `temp/flower_heatmap.json`, `temp/flower_heatmap.png` (renderer `temp/render_lora_heatmap.py`).
- `npm test` in `ui/` (Vitest `3.2.4`): 141 passed. Includes `resolveVenvPython` (`.venv` over `venv`, then `python`), the route (404, empty folder, newer mtime wins over an alphabetically earlier file, corrupt stderr, invalid JSON, invalid `config.yaml`, ambiguous turbo flags, base-child failure, local base merge to `50%`), base selection, `relativePercent`, enrichment timeout, the flower spawn above, and a real A/B spawn whose `||W||_F` was `sqrt(506)`. One-argument flower output has no `relative_update`. `npx tsc -p tsconfig.worker.json --noEmit` passed after `startJob.ts` switched to `resolveVenvPython`.
- Z-Image snapshot `04cc4abb7c5069926f75c9bfde9ef43d49423021`, 210 projections (`layers_0`..`layers_29` by `to_q`, `to_k`, `to_v`, `to_out.0`, `w1`, `w2`, `w3`): in-process base norms 35.8 s, all matched, `base_error` null. `layers.0.attention.to_q.weight` is bf16 `(3840, 3840)`. Its fp32 sum-of-squares norm was `757.9290771484375`, matching `float64` `linalg.norm` `757.9290991053741`. A rank-2 eye update with alpha `4` had `frobenius` `2.8284271247461903` (`2 * sqrt(2)`) and relative update `0.37317833686861623`. The same Refresh through Next took 14.3 s after that read.
- Manually checked at `http://localhost:3457/jobs/b7e1c2a0-4f3d-4a18-9c55-6d0e1f2a3b4c` with `npx next dev --turbopack -p 3457`, job `heatmap-relative-check`, training folder `output`. The tab did not request `/heatmap` until Refresh. The log shows one `GET /heatmap` `200`. Relative update showed `7 × 30`, scale `0.1673%`..`0.6688%`, `probe.safetensors`, and `Base:` the Z-Image snapshot above, without the unverified-snapshot note. Tooltip `layers_0 · attention_to_q: 0.3732% · Base RMS 0.1974`. Switching to `||ΔW||_F` kept the grid, showed `layers_0 · attention_to_q: 2.8284 · Base RMS 0.1974`, and left the request count at 1. The job row and folder were removed afterwards.
- Manually checked at `http://localhost:8675/jobs/c10ca475-e8e9-49fd-aa18-e13dc62fe84e` with `npx next dev --turbopack -p 8675`, job `heatmap-flower-check`, training folder `output`. The tab did not request `/heatmap` until Refresh. Flower then showed `7 × 30`, `flower.safetensors`, `step 10`, and tooltip `layers_0 · attention_to_k: 4.1048` on stable rank. The scale read `1.3691`..`6.7094`. Switching to stable rank did not add a request. A newer `step_0099.safetensors` (`training_info.step` 99, one module) replaced the grid with `1 × 1` and `step 99`. Deleting both files showed `No saved LoRA yet.` The job row and folder were removed afterwards. `temp/flower.safetensors` was left in place.
- Help card checked at `http://localhost:3000/jobs/dd6ad640-9344-4bb9-a55a-fd64026c986b` with `npx next dev --turbopack -p 3000`, job `heatmap-help-verify`, `temp/flower.safetensors` hardlinked into `output/heatmap-help-verify`. Before Refresh the shared text and the three `||ΔW||_F` action lines were visible, status was `Press Refresh`, and the scale said `No values yet.` Toggles for `stable rank`, `||B|| / ||A||`, and `effective rank` replaced only that section. No `/heatmap` request until Refresh. Refresh drew `7 × 30`. Switching back to stable rank kept the grid, showed scale `1.3691`..`6.7094`, and left the request count at 1. `Empty cells have no value (zero factor).` was absent. The job row and folder were removed afterwards. `temp/flower.safetensors` was left in place.
