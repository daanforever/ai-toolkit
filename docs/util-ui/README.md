# util-ui

`z_image_diffsynth` util-ui adds a button to the job page and delivers each click to `ZImageDiffSynthTrainer` as a row in `RuntimeCommand`. `reset_lora` sets LoRA B (`lora_up`) to zero. It runs on `end_step_hook`. The UI process does not hold the weights.

Every plan based on this file must start with a first item that requires reading this file (`docs/util-ui/README.md`) before any other step.

## File schema

Purpose: the single handoff document for continuing work on util-ui in this repo. A reader must be able to resume work from this file alone.

Rules:

- Only facts that affect continuing the work: behavior, contracts, limits, open tasks, verified results, reusable artifacts. No background, motivation, history, or filler.
- Short declarative sentences. Bullets and tables over prose. No duplicated facts: each fact lives in exactly one section.
- Keep it current: when behavior changes, edit the existing entry. Remove entries that are no longer true. Do not append change logs.
- Every clarification is a contract in this file: a question the agent asked together with its answer, and every decision. Write it into the section the fact belongs to.
- Do not rename, reorder, or add top-level sections. Do not change the numbering.

Structure (top to bottom):

| Section                      | Contains                                                                                                         | Does not contain                          |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------- |
| Intro (above)                | What util-ui does in this repo, where a click is applied, the plan rule                                         | Details covered below                     |
| `## 1. Done`                 | Implemented behavior as a contract. Subsections: `Buttons`, `Command queue`, `Scale`, `Trainer hook`             | Plans, limitations, test steps            |
| `## 2. To do`                | Unimplemented items, one bullet each, one line                                                                   | Done items, ideas without a concrete task |
| `## 3. Notes for continuing` | Subsections: `Limits` (accepted constraints), `Known issue` (confirmed defects with exact error text), `Testing` | Behavior already described in `1. Done`   |

Artifacts (commands, URLs, exact error strings, file paths, sample values) go inline in the section they belong to, in backticks. When an item moves from `2. To do` to done, delete it there and describe it in `1. Done`.

## 1. Done

### Buttons

- `JobActionBar` prop `showExtensionActions` defaults off. Only `ui/src/app/jobs/[jobID]/page.tsx` sets it. `ui/src/components/JobsTable.tsx` does not.
- The slot fetches `GET /api/jobs/:id/ui-actions` when the prop is on, `canStop` is true, and `config.process[0].type` is `z_image_diffsynth_trainer`. Buttons render in `actions.json` order, before `Play`.
- The icon map is `Undo2` from `lucide-react`. Any other icon name is not rendered. The LR controls stay `ChevronsUp` and `ChevronsDown`.
- `actions.json` is `reset_lora` / `Undo2` / `Set LoRA B to 0`. The title is the button `title`.
- A click opens a confirm dialog before POST. Title `Reset LoRA B`, type `warning`, confirm text `Reset`, message `Set the LoRA B weights of job "${job.name}" to zero? This cannot be recovered.` The dialog applies to every entry in `actions.json`. Cancel does not post. Confirm posts once.
- The control is disabled while the POST is in flight. A click does not write `job_config`.
- A failed GET logs `Error loading ui actions:`. A failed POST logs `Error posting ui action:`.

### Command queue

- Prisma model `RuntimeCommand` is the SQLite table. Columns: `id`, `jobId`, `action`, `createdAt`. `jobId` references `Job` with `onDelete: Cascade`. Index is `(jobId, id)`. There is no payload column. The accepted action is `reset_lora`.
- Button list file: `extensions_built_in/diffusion_models/z_image_diffsynth/util_ui/actions.json`. The Next route reads it from disk.
- `GET` returns `{ "actions": [ ... ] }` for `z_image_diffsynth_trainer` and `{ "actions": [] }` for any other process type. A missing job returns 404 `{ "error": "Job not found" }`. Invalid `job_config` returns 400 `{ "error": "job_config is invalid" }`.
- `POST` body is `{ "action": "reset_lora" }`. One call inserts one `RuntimeCommand` row and does not write `RuntimeParams`. An action absent from `actions.json` returns 400 `{ "error": "unknown ui action" }`. Wrong process type returns 400 `{ "error": "ui actions require z_image_diffsynth_trainer" }`. Status other than `running`, or `stop` set, returns 409 `{ "error": "job is not running" }`. A body that is not JSON returns 400 `{ "error": "Invalid JSON body" }`.
- Drain selects `id, action` for this `jobId` ordered by `id`, applies the row, then deletes that id. The connection is not held across the reset. An empty queue logs nothing and writes nothing.
- Drain runs only when `is_ui_trainer` is true and only on the main process, same gate as `_clear_runtime_columns`. A missing `RuntimeCommand` table is a no-op. A non-UI trainer is a no-op.
- `peft_dora` and no pairs write no weights, log the skip, and still delete the row.
- An unknown queued `action` raises `ValueError` with text `unknown util-ui action: {action}`. That row stays. Rows already applied in that drain are already deleted.

### Scale

- `reset_lora_b` in `extensions_built_in/diffusion_models/z_image_diffsynth/util_ui/reset.py` builds pairs with `setup_stable_lora`. `peft_dora`, full-rank, frozen A, and unrecognized modules keep that function's skip rules.
- Each pair's B is set to zero with in-place `zero_()` under `torch.no_grad()`, including non-finite values. A is not written. `apply_shrink` and `shrink_matrix` are not called.
- `pair.stable` on caller-owned pair objects is not written. `stable_lora.pt` is not read or written. Optimizer state is not read or written. Gradients are not written.
- `zero_()` runs for every dtype, including bf16 on CPU. It does not require CUDA.
- Success log: `[zimage_diffsynth] lora_reset pairs={n}`. Skip logs: `[zimage_diffsynth] lora_reset skipped: peft_dora` and `[zimage_diffsynth] lora_reset skipped: no LoRA A/B pairs`.

### Trainer hook

- `ZImageDiffSynthTrainer.end_step_hook` calls `super().end_step_hook()` and then `drain_runtime_commands`.
- `hook_before_optimizer_step` does not drain. It remains the Stable-LoRA path.

## 2. To do



## 3. Notes for continuing

### Limits

- Two clicks before the next step are two rows. Both set B to zero. The second leaves B at zero.
- The reset cannot be recovered from the weights. Optimizer moments for B are not cleared, so B moves off zero on later optimizer steps.
- A crash after B is zeroed and before the delete applies that command again on the next step. B stays zero.
- One job is one process. A second consumer is outside this design.
- `RuntimeParams` stays a setpoint store.

### Known issue

- None.

### Testing

- `venv\Scripts\python.exe -m pytest extensions_built_in/diffusion_models/z_image_diffsynth/test_util_ui.py -q` reported `16 passed`. That covers B set to zero with A unchanged, the stable flag, gradients, optimizer state, frozen and full-rank skips, `peft_dora`, no pairs, CPU bf16, two resets, an unknown action, an action absent from `actions.json`, an empty queue, a missing table, the non-UI and non-main gates, `peft_dora` consumption, `end_step_hook` order, and that `hook_before_optimizer_step` does not drain.
- From `ui/`, `npm test -- src/app/api/jobs/[jobID]/ui-actions/route.test.ts` reported `10 passed`. `GET` returns `Undo2`. `POST` accepts `reset_lora` and rejects an action absent from `actions.json`.
- Browser, against `next dev` on port 3457 with a temporary running `z_image_diffsynth_trainer` job: `Set LoRA B to 0` was the leftmost control, left of pause. Cancel closed the dialog and inserted no row. Confirm disabled the button while that POST was in flight and inserted one `reset_lora` row. The jobs table showed no reset button. The temporary job and the row were deleted afterward. A live trainer step that logs `lora_reset` was not run.
