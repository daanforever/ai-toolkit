# LoRA heatmap

A Heatmap Graph tab on `/jobs/:id` (`JobHeatmapGraph`). Opening the tab calls `GET /api/jobs/:id/heatmap`, which reads the newest LoRA `.safetensors` in the job folder and the `.heatmaps/<save-id>.json` written from the in-memory export tensors and the projection norms captured when the transformer was loaded. While `job.status` is `running` and the tab stays open, it reads again every 5 seconds, and once more when the status leaves `running`.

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
- Opening the tab requests `GET /api/jobs/${job.id}/heatmap`. Header status is `Loading...`. The body says `Loading heatmap...`. There is no Refresh button.
- Changing `job.id` drops the payload and requests the new job. Header status returns to `Loading...`.
- While a grid is already showing, a later read does not hide it. The loading placeholder is for the first read and for a job change.
- While `job.status` is `running` and this tab stays mounted, the hook reads again every 5000 ms. When status leaves `running`, it reads once more and stops. The component is mounted only while its tab is selected, so leaving the tab stops those reads.
- A failed request clears the payload. Header status is `Error`. The body shows `response.data.error` when that field is a string, otherwise the axios message, otherwise `Failed to load heatmap`.
- A later read that fails without an HTTP response keeps the grid already on screen.
- `available: false` with no `reason` keeps status success. Header status is `No saved LoRA yet`. The body says `No saved LoRA yet.`
- `available: false` with `reason: "no_heatmap"` keeps status success. Header status is `No heatmap for this LoRA`. The body says `No heatmap was saved with this LoRA.`
- `available: true` without `rows`, `cols`, or the selected metric sets the header to `Error` and shows `Heatmap response is missing {metric}.`

### Grid

- Default metric is `frobenius`. The toggles are `||ΔW||_F`, `Relative update (%)`, `||B|| / ||A||`, `stable rank`, `effective rank`, mapped to `frobenius`, `relative_update`, `balance`, `stable_rank`, `effective_rank`. Switching metrics does not request `/heatmap`.
- Drawn rows are the payload `cols` top to bottom. Drawn columns are the payload `rows` left to right. Column headers are vertical and grow with the layer id. The type-name column and the corner cell are `sticky left-0` with the card background. The header text is `{cols} × {rows}`. The grid scrolls inside `max-h-[36rem]`. Cell size is fixed (`1.5rem` by `h-5`).
- Color is linear from the min to the max of the finite numbers in the selected metric. `null` is an empty cell (`n/a`), not the low end of the scale. When min equals max, every finite cell uses the high color.
- The scale card shows that min and max, or `No values yet.` when the metric has no finite number. `relative_update` appends `%` to the scale numbers and to the cell value. `0` is shown as `0`, including `0%`. Under the scale: `{filename}`, `step {step}` when `step` is not `null`, and `mtime_ms` via `toLocaleString()`. `epoch` is not shown. When `base.path` or `base.reference` is set, the next line is `Base: {path}`, or `Base: {reference}` when `path` is null. When `base.verified_snapshot` is false, that line also says `loaded weights, not a pinned revision`. `base_error` is amber text under those lines. It does not change the header status.
- Hover sets a fixed tooltip and the cell `title` to `{row} · {col}: {formatted}` or `{row} · {col}: n/a`. When that cell's `base_rms` is finite, the text continues ` · Base RMS {formatted}`.

### Help

- The help card is under the controls and stays visible while the heatmap is loading. Heading `What this map shows` is always the three paragraphs in `SHARED_HELP`. The second heading is the selected metric label. Changing the toggle replaces only that metric's paragraphs and its `What to do:` list.
- Shared text: a snapshot saved with the newest LoRA checkpoint, not a chart over steps. The graph loads that snapshot on its own and picks up a newer checkpoint while training is running. Columns are blocks (ordered by block name, then index). Rows are module types named after the file keys: `q`, `k`, `v`, `out` are the attention query, key, value, output projections; `w1`, `w2`, `w3` are the feed-forward projections.
- Color is linear from the smallest to the largest value on the map and compares cells only with each other. Brightness is relative size, not quality. A single color means the values are close; the scale numbers say whether they are small or large.
- An empty cell: the module is absent in that block, or, for the ratio and the ranks, its up or down matrix is all zeros (usually at the start of training). For relative update, empty also means the original weight could not be used. A real zero update is shown as `0`.
- `||ΔW||_F` is the Frobenius norm of `ΔW = (alpha / rank) · up · down`: the absolute magnitude of the update in that module. It is not divided by the original weight norm, so the same value in two modules is not the same relative change. Matrices with more entries tend to have larger norms. A few cells much larger than the rest took most of the update: leave them if the samples look right; if the change shows up in the wrong place, train fewer steps or lower the learning rate. Scale values still close to zero late: train longer or raise the learning rate. Scale values large and samples look like copies of the training images: stop earlier or lower the learning rate. The colors cannot say that.
- `Relative update (%)` is `100 × ||ΔW||_F / ||W₀||_F`. `W₀` is the original dense projection this LoRA adds to, measured when the trainer loaded the transformer, before quantization or adapters. It is not read again when the graph opens. The percentage compares weight norms. It is not the change in the model output and it is not a recommended learning rate. The same percentage is the same fraction of each projection's weight norm. Color still only compares cells on this map. The tooltip shows base RMS, `||W₀||_F / sqrt(numel(W₀))`. Empty: the original weight was missing, ambiguous, the wrong shape, non-finite, or effectively zero, or the update scale is unknown. Zero: the update norm is zero and the original weight was read. A larger percentage is not automatically too high. Compare one module type across blocks and compare saves before changing a learning rate. A cell that stays far above the others is a candidate for a lower rate. One that stays near zero is a candidate for a higher rate. Check a candidate with a short A/B run at the new rate, using the same prompts and seeds. If the note under the scale says the base was not read, the percentages are unavailable and the other metrics still describe the LoRA file.
- `||B|| / ||A||` is `||up||_F / ||down||_F`. Down (A) starts random, up (B) starts at zero. It is not a measure of update strength: rescaling A and B in opposite directions leaves `ΔW` unchanged, so the ratio also reflects initialization and the per-factor learning rates. No single correct value. Close to zero across the map late: train longer, or give up a higher learning rate than down (LoRA+). A few cells far above the rest, with over-saturated or unstable samples: lower the learning rate. A uniformly higher ratio is not a problem by itself. Empty at the start: keep training. Empty late: up or down is all zeros in that module.
- `stable rank` is `||ΔW||_F² / σ_max²`, between 1 and the LoRA rank, invariant to rescaling `ΔW`, a smooth lower bound on the true rank. Near 1: almost all of the update lies along the top singular direction. Decrease the rank to make a smaller adapter. A low value is not a failed run. Most trained LoRAs use only a fraction of the rank. Near the rank: the update is spread evenly across all directions. Increase the rank only if samples still miss detail. A high value is not better by itself, and a higher rank does not always learn more. One snapshot does not show how the value changed during training.
- `effective rank` is `exp(H)`, `H` the entropy of `p_i = σ_i / Σσ_j` (Roy and Vetterli), between 1 and the LoRA rank, invariant to rescaling `ΔW`. Stable rank is dominated by the top direction. Effective rank uses the whole spectrum, so it is usually higher. Near 1: decrease the rank. Near the rank while stable rank is also high: the rank is fully used; increase it only if samples still miss detail. High while stable rank stays near 1: one direction holds almost all of the update; decrease the rank. The weaker directions are not a reason to add rank.

### API: `GET /api/jobs/:id/heatmap`

`runtime` is `nodejs`. `maxDuration` is 30. No query parameters.

Success body is the saved heatmap plus `available: true`. The object is `{ file, rows, cols, metrics, base_rms, base, base_error }`. `file` is `{ filename, path, mtime_ms, step, epoch }`. `filename`, `path`, and `mtime_ms` are taken from the selected file. `step` and `epoch` come from the sidecar and are `null` when absent. `metrics` has `frobenius`, `balance`, `stable_rank`, `effective_rank`, and `relative_update`, each a `rows` by `cols` matrix of number or `null`. `base_rms` is the same shape and is not a toggle. `base` is `{ reference, path, source, config_source, pinned, verified_snapshot }` or `null`. `source` is `name_or_path` or `sampling_name_or_path`. `config_source` on a training save is `loaded_weights`. `relative_update` is `100 × frobenius / ||W₀||_F`. It is `0` when frobenius is `0` and `||W₀||_F > 1e-12`. It is `null` when frobenius is `null`, the base norm is missing, or the base norm is at or below `1e-12`.

The file is the `.safetensors` file directly in `{trainingFolder}/{job.name}` whose header contains a `lora_down.weight` or `lora_A.weight` key and whose `mtimeMs` is greatest. Equal mtime keeps the first name `readdir` returned. A non-LoRA `.safetensors` file is skipped. An unreadable header is skipped. A missing folder, a folder with no such LoRA, or a directory whose name ends in `.safetensors` is `{ available: false }` with status 200.

The header read is the 8-byte little-endian length plus at most 8,000,000 bytes of JSON. Tensor bytes are not read. The route does not launch Python and does not open an older LoRA's sidecar. The save id is metadata `aitk_heatmap_id`, 32 hex characters. The sidecar is `{job folder}/.heatmaps/{id}.json`. A matching schema-1 document whose `checkpoint.save_id` equals that id returns the heatmap. A non-empty `error` string in that document is HTTP 500. A missing id, a missing or unreadable sidecar, another schema, an id mismatch, or a heatmap that fails validation is `{ "available": false, "reason": "no_heatmap" }` with status 200.

`pickLatestSafetensors` still picks the newest `.safetensors` by mtime, including a non-LoRA file. Scale LR uses it. The heatmap route does not.

Errors (JSON `{ error }`):

| Status | Message         | Cause                                                          |
| ------ | --------------- | -------------------------------------------------------------- |
| 404    | `Job not found` | no row in `Job`                                                |
| 500    | sidecar text    | the saved score failed, for example an unsupported adapter     |

### Scorer

- CLI score: `python toolkit/lora_heatmap.py <file.safetensors> [--scale-json <json>]`. CLI base norms: `python toolkit/lora_heatmap.py --base-norms <file.safetensors> <spec-json>`. Exit 0 prints JSON and a newline on stdout. Exit 2 prints both usage lines on stderr. Exit 1 prints the exception message on stderr. Matplotlib is not imported. One-argument score output does not include `relative_update` or `base_rms`.
- Training calls `save_lora_checkpoint` on the save-ready CPU state dict. It does not read the file back. `score_lora_tensors` uses the same module walk as `compute_lora_heatmap`. `attach_cached_base` fills `relative_update` and `base_rms` from norms captured at transformer load. A dotted module uses the same candidate stems as CLI `--base-norms`. An underscore module strips one `lora_transformer_` or `lora_unet_` prefix and a leading `_inner_dit_` / `inner_dit_`, then matches a captured stem whose `.` have been replaced by `_`, and still requires that stem's shape. Two captured stems that share the underscore form leave the cell empty. `lora_te_` names are not rewritten. The safetensors metadata key is `aitk_heatmap_id`. The sidecar is `{ "schema": 1, "checkpoint": { "save_id" }, "heatmap", "error" }`, published with a temp file in `.heatmaps` and `os.replace`. One sidecar per emitted file, including both files from `Wan2214bModel.save_lora`. Unsupported formats store the exception text in `error` and keep the checkpoint. A failed weight write raises and leaves no sidecar. A failed sidecar write is logged and does not fail the save. `.heatmaps` is outside the resume globs. Replacing a file removes the previous sidecar. `clean_up_saves` removes the paired sidecar with the checkpoint.
- `capture_loaded_base` runs on the checkpoint-writing rank after the dense module exists and before quantization or an assistant merge, for the Z-Image and Z-Image DiffSynth main and sampling transformers. The reduction is fp32 in row blocks of about 1 MB. Stored values are the Frobenius norm, RMS, and shape. An assistant LoRA, an accuracy-recovery adapter, or a `qtype` containing `|` stores `base norms are not read when an assistant LoRA or accuracy recovery adapter changes the base weights` and does not scan. The active snapshot is sampling when `_train_on_turbo` or `turbo_teacher_weight` is true and `sampling_name_or_path` is a different path; otherwise main. Both flags true set `ambiguous training base: turbo_teacher_weight and turbo_lora are both true`. Any other arch sets `base norms are not supported for arch {arch}`. `verified_snapshot` is true only when the loaded reference is a local directory. `pinned` is false. `config_source` is `loaded_weights`. The loader does not pass `model.revision` into `from_pretrained`.
- Keys: `{prefix}.lora_down.weight` or `{prefix}.lora_A.weight` shaped `(rank, in)`, `{prefix}.lora_up.weight` or `{prefix}.lora_B.weight` shaped `(out, rank)`, optional scalar `{prefix}.alpha`. `A` is down and `B` is up. Other keys are ignored. A module with both spellings raises `conflicting LoRA factor names for {module}`. Computation is fp32 on CPU. Serialized `scale` is `alpha / rank`. Missing alpha and alpha `0` on a down/up module use `scale` 1. An A/B module with serialized alpha uses that same rule. An A/B module without alpha uses the scale spec: alpha `0` means alpha = rank, then `alpha / sqrt(rank)` when `use_rslora` is true and `alpha / rank` otherwise. Without a spec, its `frobenius` is `null` and the scale-independent metrics remain.
- `frobenius` is `scale * ||up @ down||_F` from the `rank x rank` Gram matrices. `balance` is `||up||_F / ||down||_F`. `stable_rank` is `||dW||_F^2 / ||dW||_2^2`. `effective_rank` is `exp(entropy)` of the singular values, with `p_i = sigma_i / sum(sigma)`. Singular values come from a reduced QR of `down.T` and `up`, then an SVD of the `rank x rank` core, when both `in` and `out` are at least `rank`. Otherwise they come from `svdvals(up @ down)`.
- `||down||_F` or `||up||_F` at or below `1e-12` sets `balance`, `stable_rank`, and `effective_rank` to `null`. `frobenius` stays a number (`0` when the product is zero). A negative Gram product within `1e-5` of `trace(down) + trace(up) + 1` is clamped to `0`. A larger negative value raises `negative Frobenius energy {fro2}`. Rank metrics use the singular values of `up @ down`, so `scale` cancels.
- The earliest `single_transformer_blocks`, `transformer_blocks`, `double_blocks`, `single_blocks`, `context_refiner`, `noise_refiner`, `layers`, `blocks`, `layer`, or `block` index becomes the row id (`layers_0`, `noise_refiner_1`). Longer names are tried before shorter ones, so `blocks` does not take `double_blocks`. The remainder, with `.` turned into `_`, is the column. An empty remainder is the column `weight`. No such index uses row `other`. Rows with an index sort by block name then index; `other` is last. Columns sort alphabetically. A module present in only some rows is `null` in the others.
- `LyCORIS/LoKr weights are not supported (found {key}). Expected lora_down/lora_up.`
- `DoRA weights are not supported (found {key}). Expected lora_down/lora_up or lora_A/lora_B weights.` A `lora_magnitude` key or a key ending in `.magnitude` is DoRA. LoKr is reported first.
- `PEFT lora_A/lora_B weights are not supported (found {key}). Expected lora_A.weight/lora_B.weight.` This is only for A/B keys that are not the `.weight` matrices.
- `No lora_down.weight or lora_A.weight tensors found. Expected a LoRA safetensors file.`
- CLI `--base-norms` still reads `W₀` from a checkpoint and does not build `ΔW`. The training save and the tab do not call it. Dotted prefixes strip `base_model.model.`, `lora_transformer.`, `diffusion_model.`, `transformer.`, and `._inner_dit.` or a leading `_inner_dit.`. The candidate keys are the stripped stem and the original stem, each plus `.weight`. A prefix with no `.`, or one that still starts with `lora_`, has no candidate. A match must be the only candidate with shape `(out, in)` and dtype `F64`, `F32`, `F16`, or `BF16`, and every value must be finite. `base_norm` is the fp32 sum-of-squares norm. `base_rms` is that norm divided by `sqrt(numel)`. Zero and non-finite weights leave `base_norm` `null` only for the non-finite case; a zero tensor is `0`. More than one shape-compatible candidate leaves the cell null. `F8` dtype raises `quantized base weights are not supported ({dtype})`. The checkpoint root is `{reference}/transformer` when that directory exists, otherwise `{reference}`. The layout is `diffusion_pytorch_model.safetensors.index.json` plus local shard names, or one `diffusion_pytorch_model.safetensors`. A Hub id uses `snapshot_download` with `local_files_only=True` and the recorded revision. A missing local path, uncached Hub id, bad index, missing shard, or unsupported arch sets `base_error` and returns null matrices with the LoRA `rows` and `cols`. `No LoRA module matched a base weight` means every cell missed. `base_path` is the resolved model directory when the directory was opened.
- `non-matrix LoRA weights down={shape} up={shape}. Conv LoRA is not supported.`
- Also exit 1 for the CLI: a missing file, a corrupt safetensors file, alpha that is not a scalar, rank mismatch, a module missing up or down, a duplicate tensor, two modules mapped to the same cell, `training_info` that is not JSON or not an object. On a training save those scoring errors are stored in the sidecar and the checkpoint is kept.

## 2. To do

## 3. Notes for continuing

### Limits

- Only files directly in the job folder are considered. Checkpoints in a subdirectory are ignored. The newest LoRA by header and mtime wins. A newer non-LoRA file does not hide it.
- A checkpoint with no `aitk_heatmap_id`, or whose sidecar is missing or does not match, is not scored on request.
- Relative update uses norms captured when the Z-Image or Z-Image DiffSynth transformer was loaded. The tab does not reopen the base checkpoint. Assistant, accuracy recovery, and a `qtype` containing `|` leave it empty.
- Conv LoRA, DoRA, and LyCORIS/LoKr are rejected into the sidecar error. The checkpoint is still saved. `lora_A.weight` / `lora_B.weight` are scored as down/up. Any other key is skipped, and the factor pair is still scored.
- One snapshot. The help text does not know whether a number rose or fell across saves.
- `resolveVenvPython` checks that the `.venv` or `venv` directory exists, not that the interpreter file exists. The heatmap route does not call it.
- The tab keeps one `/heatmap` request in flight. A newer request waits until it finishes.
- The help copy is fixed English in `JobHeatmapGraph.tsx`. It is not loaded from this file.
- `.heatmaps` is not listed by the job files API. Cloning a job copies the folder, so the sidecar stays with the renamed checkpoint.

### Known issue

- None.

### Testing

- `venv\Scripts\python.exe -m pytest testing/test_lora_heatmap.py testing/test_lora_heatmap_save.py -q`: 51 passed in 21.46s. The first file checks a synthetic LoRA against `scale * ||up @ down||_F` and the singular values of that product. Cases: bf16, `in` or `out` below rank, zero up (`null` balance and ranks), missing alpha, alpha `0`, no layer index (row `other`), z-image block names including `noise_refiner` and dotted `diffusion_model.layers.N`, A/B parity with serialized alpha, configured A/B scale, rsLoRA `alpha / sqrt(rank)`, unknown A/B scale (`frobenius` null), down/up ignoring a scale spec, conflicting factor names, DoRA, non-weight `lora_A`, LoKr, conv weights, CLI exit 0/1/2, corrupt bytes, single-file and indexed-shard base norms, bf16 base, zero update, zero base, underscore names, wrong shape, ambiguous keys, non-finite base, float8 base, missing path. The second file checks in-memory score parity, save identity, replacement, a failed weight write, a failed sidecar write, resume-glob exclusion, Z-Image and DiffSynth capture order, distinct main and sampling norms, underscore trainer keys against canonical stems, and the Wan 2.2 split save.
- `temp/flower.safetensors` (present, gitignored): 30 rows `layers_0`..`layers_29`, 7 columns `attention_to_k`, `attention_to_out_0`, `attention_to_q`, `attention_to_v`, `feed_forward_w1`, `feed_forward_w2`, `feed_forward_w3`, `file.step` 10, rank 16, no nulls. `frobenius` 0.0342..0.0754, `balance` 0.000256..0.000562, `stable_rank` 1.37..6.71, `effective_rank` 7.08..15.53. In-process score about 0.25 s. Artifacts: `temp/flower_heatmap.json`, `temp/flower_heatmap.png` (renderer `temp/render_lora_heatmap.py`).
- `npm test` in `ui/` (Vitest `3.2.4`): 16 files, 133 passed. Includes `resolveVenvPython` (`.venv` over `venv`, then `python`), the heatmap route (404, no LoRA, a saved map, `no_heatmap`, a saved scoring error, and no Python spawn), header selection (a newer non-LoRA does not hide the LoRA, a newer legacy LoRA does not fall back), and the watch actions (open, stop, job change, idle). One-argument flower output has no `relative_update`.
- One 3840×3840 bf16 projection on CUDA: first `dense_fro_rms` call 0.3394 s with 2,872,832 bytes extra peak; 0.0116 s per call after warmup. A 2048×2048 CUDA capture stayed under 4 MB above the tensor.
- CLI `--base-norms` on Z-Image snapshot `04cc4abb7c5069926f75c9bfde9ef43d49423021`, 210 projections (`layers_0`..`layers_29` by `to_q`, `to_k`, `to_v`, `to_out.0`, `w1`, `w2`, `w3`): 35.8 s, all matched, `base_error` null. `layers.0.attention.to_q.weight` is bf16 `(3840, 3840)`. Its fp32 sum-of-squares norm was `757.9290771484375`, matching `float64` `linalg.norm` `757.9290991053741`. A rank-2 eye update with alpha `4` had `frobenius` `2.8284271247461903` (`2 * sqrt(2)`) and relative update `0.37317833686861623`.
- A full Z-Image or Z-Image DiffSynth training job was not run. A browser pass of the tab was not run.
