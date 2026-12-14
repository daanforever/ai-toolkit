import fs from 'fs';
import os from 'os';
import path from 'path';
import { afterEach, describe, expect, it } from 'vitest';
import { pickLatestSafetensors, readLatestLoRAHeatmap } from '@/server/jobHeatmap';

const roots: string[] = [];

function tempDir(): string {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'heatmap-read-'));
  roots.push(root);
  return root;
}

afterEach(() => {
  while (roots.length > 0) {
    const root = roots.pop();
    if (root) fs.rmSync(root, { recursive: true, force: true });
  }
});

function writeSafetensors(file: string, keys: string[], metadata: Record<string, string> = {}): void {
  const header: Record<string, unknown> = {};
  if (Object.keys(metadata).length > 0) header.__metadata__ = metadata;
  const payload = Buffer.alloc(Math.max(keys.length, 1) * 4);
  keys.forEach((key, index) => {
    const start = index * 4;
    header[key] = { dtype: 'F32', shape: [1, 1], data_offsets: [start, start + 4] };
  });
  const json = Buffer.from(JSON.stringify(header));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(json.length));
  fs.writeFileSync(file, Buffer.concat([length, json, payload]));
}

const loraKey = 'diffusion_model.layers.0.attention.to_q.lora_A.weight';

function heatmapBody() {
  return {
    file: { filename: 'stored.safetensors', path: 'D:/stored.safetensors', mtime_ms: 1, step: 10, epoch: 2 },
    rows: ['layers_0'],
    cols: ['attention_to_q'],
    metrics: {
      frobenius: [[1.5]],
      balance: [[0.2]],
      stable_rank: [[1.1]],
      effective_rank: [[1.4]],
      relative_update: [[12]],
    },
    base_rms: [[0.4]],
    base: {
      reference: 'D:/models/z-image',
      path: 'D:/models/z-image',
      source: 'name_or_path',
      config_source: 'loaded_weights',
      pinned: false,
      verified_snapshot: true,
    },
    base_error: null,
  };
}

function writeSidecar(folder: string, id: string, heatmap: unknown, error: string | null = null, schema = 1): void {
  const dir = path.join(folder, '.heatmaps');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(
    path.join(dir, `${id}.json`),
    JSON.stringify({ schema, checkpoint: { save_id: id }, heatmap, error }),
  );
}

describe('pickLatestSafetensors', () => {
  it('keeps the newest safetensors file even when it is not a LoRA', () => {
    const folder = tempDir();
    const lora = path.join(folder, 'lora.safetensors');
    const extra = path.join(folder, 'embedding.safetensors');
    writeSafetensors(lora, [loraKey]);
    writeSafetensors(extra, ['emb.weight']);
    const older = new Date('2020-01-01T00:00:00Z');
    const newer = new Date('2024-01-01T00:00:00Z');
    fs.utimesSync(lora, older, older);
    fs.utimesSync(extra, newer, newer);
    expect(pickLatestSafetensors(folder)).toBe(extra);
  });
});

describe('readLatestLoRAHeatmap', () => {
  it('returns none when the folder has no LoRA', () => {
    const folder = tempDir();
    writeSafetensors(path.join(folder, 'embedding.safetensors'), ['emb.weight']);
    expect(readLatestLoRAHeatmap(folder)).toEqual({ kind: 'none' });
  });

  it('returns the saved map and replaces the displayed file identity', () => {
    const folder = tempDir();
    const id = 'a'.repeat(32);
    const file = path.join(folder, 'renamed_000000010.safetensors');
    writeSafetensors(file, [loraKey], { aitk_heatmap_id: id });
    writeSidecar(folder, id, heatmapBody());
    const result = readLatestLoRAHeatmap(folder);
    expect(result.kind).toBe('ready');
    if (result.kind !== 'ready') return;
    expect(result.body.file).toMatchObject({
      filename: 'renamed_000000010.safetensors',
      path: file,
      step: 10,
      epoch: 2,
    });
    expect((result.body.metrics as { frobenius: number[][] }).frobenius).toEqual([[1.5]]);
  });

  it('does not hide a LoRA behind a newer auxiliary file', () => {
    const folder = tempDir();
    const id = 'b'.repeat(32);
    const lora = path.join(folder, 'lora.safetensors');
    const extra = path.join(folder, 'embedding.safetensors');
    writeSafetensors(lora, [loraKey], { aitk_heatmap_id: id });
    writeSafetensors(extra, ['emb.weight']);
    fs.utimesSync(lora, new Date('2020-01-01T00:00:00Z'), new Date('2020-01-01T00:00:00Z'));
    fs.utimesSync(extra, new Date('2024-01-01T00:00:00Z'), new Date('2024-01-01T00:00:00Z'));
    writeSidecar(folder, id, heatmapBody());
    expect(readLatestLoRAHeatmap(folder).kind).toBe('ready');
  });

  it('does not fall back to an older map when the newest LoRA has none', () => {
    const folder = tempDir();
    const id = 'c'.repeat(32);
    const older = path.join(folder, 'old.safetensors');
    const newer = path.join(folder, 'new.safetensors');
    writeSafetensors(older, [loraKey], { aitk_heatmap_id: id });
    writeSafetensors(newer, [loraKey]);
    fs.utimesSync(older, new Date('2020-01-01T00:00:00Z'), new Date('2020-01-01T00:00:00Z'));
    fs.utimesSync(newer, new Date('2024-01-01T00:00:00Z'), new Date('2024-01-01T00:00:00Z'));
    writeSidecar(folder, id, heatmapBody());
    expect(readLatestLoRAHeatmap(folder)).toEqual({ kind: 'missing' });
  });

  it('returns a saved scoring failure and rejects a mismatched id', () => {
    const folder = tempDir();
    const id = 'd'.repeat(32);
    const file = path.join(folder, 'bad.safetensors');
    writeSafetensors(file, [loraKey], { aitk_heatmap_id: id });
    writeSidecar(folder, id, null, 'DoRA weights are not supported');
    expect(readLatestLoRAHeatmap(folder)).toEqual({ kind: 'failed', message: 'DoRA weights are not supported' });

    writeSidecar(folder, id, heatmapBody(), null, 2);
    expect(readLatestLoRAHeatmap(folder)).toEqual({ kind: 'missing' });
  });
});
