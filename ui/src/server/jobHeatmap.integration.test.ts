import { spawnSync } from 'child_process';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { describe, expect, it } from 'vitest';
import { TOOLKIT_ROOT, resolveVenvPython } from '@/paths';
import { applyBaseNorms, runLoraBaseNorms, runLoraHeatmap } from '@/server/jobHeatmap';

const flower = path.join(TOOLKIT_ROOT, 'temp', 'flower.safetensors');

describe('runLoraHeatmap', () => {
  it('scores the flower LoRA with the project venv', async () => {
    if (!fs.existsSync(flower)) return;
    const python = resolveVenvPython(TOOLKIT_ROOT);
    expect(fs.existsSync(python)).toBe(true);
    const payload = await runLoraHeatmap(python, TOOLKIT_ROOT, flower);
    const rows = payload.rows as unknown[];
    const cols = payload.cols as unknown[];
    const metrics = payload.metrics as Record<string, unknown[][]>;
    expect(rows).toHaveLength(30);
    expect(cols).toHaveLength(7);
    expect(metrics.frobenius).toHaveLength(30);
    expect(metrics.relative_update).toBeUndefined();
    expect(metrics.stable_rank[0]).toHaveLength(7);
    const file = payload.file as { step: number };
    expect(file.step).toBe(10);
  }, 60_000);

  it('reads A/B weights and a local base checkpoint', async () => {
    const python = resolveVenvPython(TOOLKIT_ROOT);
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'heatmap-base-'));
    const writer = path.join(root, 'write_fixture.py');
    fs.writeFileSync(
      writer,
      [
        'import os',
        'import torch',
        'from safetensors.torch import save_file',
        `root = ${JSON.stringify(root)}`,
        'base = os.path.join(root, "base", "transformer")',
        'os.makedirs(base)',
        'save_file({',
        '    "diffusion_model.layers.0.attention.to_q.lora_A.weight": torch.eye(2, 4),',
        '    "diffusion_model.layers.0.attention.to_q.lora_B.weight": torch.eye(3, 2),',
        '    "diffusion_model.layers.0.attention.to_q.alpha": torch.tensor(4.0),',
        '}, os.path.join(root, "lora.safetensors"))',
        'save_file(',
        '    {"layers.0.attention.to_q.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4)},',
        '    os.path.join(base, "diffusion_pytorch_model.safetensors"),',
        ')',
        '',
      ].join('\n'),
    );
    try {
      const wrote = spawnSync(python, [writer], { encoding: 'utf8' });
      expect(wrote.status, wrote.stderr).toBe(0);
      const lora = path.join(root, 'lora.safetensors');
      const score = await runLoraHeatmap(python, TOOLKIT_ROOT, lora, {
        scaleJson: JSON.stringify({ alpha: 99, use_rslora: true }),
      });
      const norms = await runLoraBaseNorms(
        python,
        TOOLKIT_ROOT,
        lora,
        JSON.stringify({ reference: path.join(root, 'base'), revision: null, arch: 'zimage' }),
        20_000,
      );
      const merged = applyBaseNorms(score, norms, {
        reference: path.join(root, 'base'),
        source: 'name_or_path',
        config_source: 'yaml',
        pinned: false,
        verified_snapshot: true,
        path: null,
      });
      const frobenius = (score.metrics as { frobenius: number[][] }).frobenius[0][0];
      const baseNorm = (norms.base_norm as number[][])[0][0];
      const relative = (merged.metrics as { relative_update: number[][] }).relative_update[0][0];
      expect(frobenius).toBeGreaterThan(0);
      expect(baseNorm).toBeCloseTo(Math.sqrt(506), 5);
      expect(relative).toBeCloseTo((100 * frobenius) / baseNorm, 5);
      expect(merged.base_error).toBeNull();
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  }, 60_000);
});
