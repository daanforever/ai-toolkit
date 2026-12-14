import fs from 'fs';
import os from 'os';
import path from 'path';
import { NextRequest } from 'next/server';
import { afterEach, describe, expect, it, vi } from 'vitest';

const state = vi.hoisted(() => ({
  job: null as { id: string; name: string; job_config?: string } | null,
  training: '',
}));

const spawnMock = vi.hoisted(() => vi.fn());

vi.mock('@prisma/client', () => ({
  PrismaClient: class {
    job = {
      findUnique: async () => state.job,
    };
  },
}));

vi.mock('@/server/settings', () => ({
  getTrainingFolder: async () => state.training,
}));

vi.mock('child_process', () => ({
  spawn: (...args: unknown[]) => spawnMock(...args),
}));

import { GET } from '@/app/api/jobs/[jobID]/heatmap/route';

const roots: string[] = [];

function makeTraining(): string {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'heatmap-route-'));
  roots.push(root);
  return root;
}

afterEach(() => {
  state.job = null;
  state.training = '';
  spawnMock.mockReset();
  while (roots.length > 0) {
    const root = roots.pop();
    if (root) fs.rmSync(root, { recursive: true, force: true });
  }
});

function request(jobID: string): Promise<Response> {
  return GET(new NextRequest(`http://localhost/api/jobs/${jobID}/heatmap`), {
    params: Promise.resolve({ jobID }) as unknown as { jobID: string },
  });
}

function writeSafetensors(file: string, metadata: Record<string, string> = {}): void {
  const header: Record<string, unknown> = {
    __metadata__: metadata,
    'diffusion_model.layers.0.attention.to_q.lora_A.weight': { dtype: 'F32', shape: [1, 1], data_offsets: [0, 4] },
  };
  const json = Buffer.from(JSON.stringify(header));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(json.length));
  fs.writeFileSync(file, Buffer.concat([length, json, Buffer.alloc(4)]));
}

describe('GET /api/jobs/:id/heatmap', () => {
  it('returns 404 when the job does not exist', async () => {
    const response = await request('missing');
    expect(response.status).toBe(404);
    expect(await response.json()).toEqual({ error: 'Job not found' });
    expect(spawnMock).not.toHaveBeenCalled();
  });

  it('returns available false when the job folder has no LoRA', async () => {
    const training = makeTraining();
    fs.mkdirSync(path.join(training, 'empty-job'));
    fs.writeFileSync(path.join(training, 'empty-job', 'log.txt'), 'no weights');
    state.training = training;
    state.job = { id: 'job-1', name: 'empty-job' };

    const response = await request('job-1');
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ available: false });
    expect(spawnMock).not.toHaveBeenCalled();
  });

  it('returns a saved heatmap without launching Python', async () => {
    const training = makeTraining();
    const folder = path.join(training, 'flower');
    fs.mkdirSync(folder);
    const id = 'e'.repeat(32);
    writeSafetensors(path.join(folder, 'flower_000000010.safetensors'), { aitk_heatmap_id: id });
    const heatmap = {
      file: { filename: 'other.safetensors', path: 'D:/other.safetensors', mtime_ms: 1, step: 10, epoch: 1 },
      rows: ['layers_0'],
      cols: ['attention_to_q'],
      metrics: {
        frobenius: [[1.5]],
        balance: [[0.2]],
        stable_rank: [[1.1]],
        effective_rank: [[1.4]],
        relative_update: [[7]],
      },
      base_rms: [[0.2]],
      base: null,
      base_error: null,
    };
    fs.mkdirSync(path.join(folder, '.heatmaps'));
    fs.writeFileSync(
      path.join(folder, '.heatmaps', `${id}.json`),
      JSON.stringify({ schema: 1, checkpoint: { save_id: id }, heatmap, error: null }),
    );
    state.training = training;
    state.job = { id: 'job-2', name: 'flower' };

    const response = await request('job-2');
    expect(response.status).toBe(200);
    const body = await response.json();
    expect(body.available).toBe(true);
    expect(body.file.filename).toBe('flower_000000010.safetensors');
    expect(body.file.step).toBe(10);
    expect(body.metrics.frobenius).toEqual([[1.5]]);
    expect(spawnMock).not.toHaveBeenCalled();
  });

  it('reports a LoRA that was saved without a heatmap', async () => {
    const training = makeTraining();
    const folder = path.join(training, 'legacy');
    fs.mkdirSync(folder);
    writeSafetensors(path.join(folder, 'legacy.safetensors'));
    state.training = training;
    state.job = { id: 'job-3', name: 'legacy' };

    const response = await request('job-3');
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ available: false, reason: 'no_heatmap' });
    expect(spawnMock).not.toHaveBeenCalled();
  });

  it('returns the scoring error stored with the checkpoint', async () => {
    const training = makeTraining();
    const folder = path.join(training, 'dora');
    fs.mkdirSync(folder);
    const id = 'f'.repeat(32);
    writeSafetensors(path.join(folder, 'dora.safetensors'), { aitk_heatmap_id: id });
    fs.mkdirSync(path.join(folder, '.heatmaps'));
    fs.writeFileSync(
      path.join(folder, '.heatmaps', `${id}.json`),
      JSON.stringify({ schema: 1, checkpoint: { save_id: id }, heatmap: null, error: 'DoRA weights are not supported' }),
    );
    state.training = training;
    state.job = { id: 'job-4', name: 'dora' };

    const response = await request('job-4');
    expect(response.status).toBe(500);
    expect(await response.json()).toEqual({ error: 'DoRA weights are not supported' });
    expect(spawnMock).not.toHaveBeenCalled();
  });
});
