import fs from 'fs';
import os from 'os';
import path from 'path';
import { afterEach, describe, expect, it } from 'vitest';
import { readLatestLoRAHeatmap } from '@/server/jobHeatmap';

const roots: string[] = [];

afterEach(() => {
  while (roots.length > 0) {
    const root = roots.pop();
    if (root) fs.rmSync(root, { recursive: true, force: true });
  }
});

describe('saved heatmap identity', () => {
  it('follows a renamed checkpoint through the save id', () => {
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'heatmap-clone-'));
    roots.push(folder);
    const id = '1234567890abcdef1234567890abcdef';
    const source = path.join(folder, 'source_000000004.safetensors');
    const header = {
      __metadata__: { aitk_heatmap_id: id },
      'diffusion_model.layers.0.attention.to_q.lora_down.weight': { dtype: 'F32', shape: [1, 1], data_offsets: [0, 4] },
    };
    const json = Buffer.from(JSON.stringify(header));
    const length = Buffer.alloc(8);
    length.writeBigUInt64LE(BigInt(json.length));
    fs.writeFileSync(source, Buffer.concat([length, json, Buffer.alloc(4)]));
    fs.mkdirSync(path.join(folder, '.heatmaps'));
    fs.writeFileSync(
      path.join(folder, '.heatmaps', `${id}.json`),
      JSON.stringify({
        schema: 1,
        checkpoint: { save_id: id },
        error: null,
        heatmap: {
          file: { filename: 'source_000000004.safetensors', path: source, mtime_ms: 1, step: 4, epoch: null },
          rows: ['layers_0'],
          cols: ['attention_to_q'],
          metrics: {
            frobenius: [[2]],
            balance: [[1]],
            stable_rank: [[1]],
            effective_rank: [[1]],
            relative_update: [[null]],
          },
          base_rms: [[null]],
          base: null,
          base_error: 'base norms were not captured',
        },
      }),
    );
    const renamed = path.join(folder, 'clone_000000004.safetensors');
    fs.renameSync(source, renamed);
    const result = readLatestLoRAHeatmap(folder);
    expect(result.kind).toBe('ready');
    if (result.kind !== 'ready') return;
    expect(result.body.file).toMatchObject({ filename: 'clone_000000004.safetensors', path: renamed, step: 4 });
  });
});
