import { EventEmitter } from 'events';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { NextRequest } from 'next/server';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { resolveVenvPython, TOOLKIT_ROOT } from '@/paths';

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

function fakeChild(stdout: string, stderr: string, code: number) {
  const child = new EventEmitter() as EventEmitter & {
    stdout: EventEmitter;
    stderr: EventEmitter;
    kill: ReturnType<typeof vi.fn>;
  };
  child.stdout = new EventEmitter();
  child.stderr = new EventEmitter();
  child.kill = vi.fn();
  process.nextTick(() => {
    if (stdout) child.stdout.emit('data', Buffer.from(stdout));
    if (stderr) child.stderr.emit('data', stderr);
    child.emit('close', code);
  });
  return child;
}

describe('GET /api/jobs/:id/heatmap', () => {
  it('returns 404 when the job does not exist', async () => {
    const response = await request('missing');
    expect(response.status).toBe(404);
    expect(await response.json()).toEqual({ error: 'Job not found' });
    expect(spawnMock).not.toHaveBeenCalled();
  });

  it('returns available false when the job folder has no safetensors', async () => {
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

  it('scores the newest safetensors file', async () => {
    const training = makeTraining();
    const jobFolder = path.join(training, 'flower');
    fs.mkdirSync(jobFolder);
    const older = path.join(jobFolder, 'a_old.safetensors');
    const newer = path.join(jobFolder, 'z_new.safetensors');
    fs.writeFileSync(older, 'old');
    fs.writeFileSync(newer, 'new');
    fs.utimesSync(older, new Date('2020-01-01T00:00:00Z'), new Date('2020-01-01T00:00:00Z'));
    fs.utimesSync(newer, new Date('2024-06-01T00:00:00Z'), new Date('2024-06-01T00:00:00Z'));
    state.training = training;
    state.job = { id: 'job-2', name: 'flower' };

    const payload = {
      rows: ['layers_0'],
      cols: ['attention_to_q'],
      metrics: { frobenius: [[1.5]] },
      file: { filename: 'z_new.safetensors', path: newer, mtime_ms: 1, step: 10, epoch: 1 },
    };
    spawnMock.mockImplementation(() => fakeChild(JSON.stringify(payload), '', 0));

    const response = await request('job-2');
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      ...payload,
      metrics: { ...payload.metrics, relative_update: [[null]] },
      base_rms: [[null]],
      base: null,
      base_error: 'Invalid job_config JSON: Unexpected end of JSON input',
      available: true,
    });
    expect(spawnMock).toHaveBeenCalledTimes(1);
    const [python, args] = spawnMock.mock.calls[0];
    expect(python).toBe(resolveVenvPython(TOOLKIT_ROOT));
    expect(args[0]).toBe(path.join(TOOLKIT_ROOT, 'toolkit', 'lora_heatmap.py'));
    expect(args[1]).toBe(newer);
    expect(args).toHaveLength(2);
  });

  it('returns the script error for a corrupt file', async () => {
    const training = makeTraining();
    const jobFolder = path.join(training, 'broken');
    fs.mkdirSync(jobFolder);
    fs.writeFileSync(path.join(jobFolder, 'broken.safetensors'), 'not a header');
    state.training = training;
    state.job = { id: 'job-3', name: 'broken' };
    spawnMock.mockImplementation(() => fakeChild('', 'header too small\n', 1));

    const response = await request('job-3');
    expect(response.status).toBe(500);
    const body = await response.json();
    expect(body.error).toContain('header too small');
  });

  it('returns 500 when the script prints invalid JSON', async () => {
    const training = makeTraining();
    const jobFolder = path.join(training, 'badjson');
    fs.mkdirSync(jobFolder);
    fs.writeFileSync(path.join(jobFolder, 'weights.safetensors'), 'x');
    state.training = training;
    state.job = { id: 'job-4', name: 'badjson' };
    spawnMock.mockImplementation(() => fakeChild('not-json', '', 0));

    const response = await request('job-4');
    expect(response.status).toBe(500);
    const body = await response.json();
    expect(body.error).toContain('invalid JSON');
  });

  it('merges base norms for the configured local checkpoint', async () => {
    const training = makeTraining();
    const jobFolder = path.join(training, 'flower');
    fs.mkdirSync(jobFolder);
    const lora = path.join(jobFolder, 'lora.safetensors');
    fs.writeFileSync(lora, 'weights');
    fs.writeFileSync(
      path.join(jobFolder, 'config.yaml'),
      [
        'config:',
        '  process:',
        '    - model:',
        '        name_or_path: D:/models/z-image',
        '        arch: zimage',
        '        revision: pinned-rev',
        '      train:',
        '        turbo_teacher_weight: false',
        '      network:',
        '        type: lora',
        '        linear_alpha: 16',
        '        network_kwargs:',
        '          use_rslora: true',
        '',
      ].join('\n'),
    );
    state.training = training;
    state.job = { id: 'job-5', name: 'flower', job_config: '{}' };

    const score = {
      rows: ['layers_0'],
      cols: ['attention_to_q'],
      metrics: { frobenius: [[2]] },
      file: { filename: 'lora.safetensors', path: lora, mtime_ms: 1, step: 4, epoch: 1 },
    };
    const norms = {
      base_error: null,
      base_path: 'D:/models/z-image',
      rows: ['layers_0'],
      cols: ['attention_to_q'],
      base_norm: [[4]],
      base_rms: [[0.5]],
    };
    spawnMock.mockImplementation((_python: string, args: string[]) => {
      if (args[1] === '--base-norms') return fakeChild(JSON.stringify(norms), '', 0);
      return fakeChild(JSON.stringify(score), '', 0);
    });

    const response = await request('job-5');
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      ...score,
      metrics: { frobenius: [[2]], relative_update: [[50]] },
      base_rms: [[0.5]],
      base: {
        reference: 'D:/models/z-image',
        source: 'name_or_path',
        config_source: 'yaml',
        pinned: true,
        verified_snapshot: true,
        path: 'D:/models/z-image',
      },
      base_error: null,
      available: true,
    });
    expect(spawnMock).toHaveBeenCalledTimes(2);
    const scoreArgs = spawnMock.mock.calls[0][1] as string[];
    expect(scoreArgs[1]).toBe(lora);
    expect(scoreArgs[2]).toBe('--scale-json');
    expect(JSON.parse(scoreArgs[3])).toEqual({ alpha: 16, use_rslora: true });
    const normArgs = spawnMock.mock.calls[1][1] as string[];
    expect(normArgs[1]).toBe('--base-norms');
    expect(normArgs[2]).toBe(lora);
    expect(JSON.parse(normArgs[3])).toEqual({
      reference: 'D:/models/z-image',
      revision: 'pinned-rev',
      arch: 'zimage',
    });
  });

  it('keeps the LoRA score when config.yaml is invalid', async () => {
    const training = makeTraining();
    const jobFolder = path.join(training, 'flower');
    fs.mkdirSync(jobFolder);
    fs.writeFileSync(path.join(jobFolder, 'lora.safetensors'), 'weights');
    fs.writeFileSync(path.join(jobFolder, 'config.yaml'), '');
    state.training = training;
    state.job = { id: 'job-6', name: 'flower', job_config: '{"config":{"process":[{}]}}' };
    const score = {
      rows: ['layers_0'],
      cols: ['attention_to_q'],
      metrics: { frobenius: [[1.25]] },
      file: { filename: 'lora.safetensors', path: 'lora', mtime_ms: 1, step: null, epoch: null },
    };
    spawnMock.mockImplementation(() => fakeChild(JSON.stringify(score), '', 0));

    const response = await request('job-6');
    expect(response.status).toBe(200);
    const body = await response.json();
    expect(body.available).toBe(true);
    expect(body.metrics.frobenius).toEqual([[1.25]]);
    expect(body.metrics.relative_update).toEqual([[null]]);
    expect(body.base_error).toMatch(/Job config must be an object/);
    expect(spawnMock).toHaveBeenCalledTimes(1);
  });

  it('does not guess a base when turbo modes are combined', async () => {
    const training = makeTraining();
    const jobFolder = path.join(training, 'flower');
    fs.mkdirSync(jobFolder);
    fs.writeFileSync(path.join(jobFolder, 'lora.safetensors'), 'weights');
    fs.writeFileSync(
      path.join(jobFolder, 'config.yaml'),
      [
        'config:',
        '  process:',
        '    - model:',
        '        name_or_path: D:/models/base',
        '        sampling_name_or_path: D:/models/turbo',
        '        arch: zimage_diffsynth',
        '      train:',
        '        turbo_teacher_weight: true',
        '        turbo_lora: true',
        '      network:',
        '        type: peft',
        '        linear_alpha: 8',
        '',
      ].join('\n'),
    );
    state.training = training;
    state.job = { id: 'job-7', name: 'flower' };
    const score = {
      rows: ['layers_0'],
      cols: ['attention_to_q'],
      metrics: { frobenius: [[3]] },
      file: { filename: 'lora.safetensors', path: 'lora', mtime_ms: 1, step: 1, epoch: 0 },
    };
    spawnMock.mockImplementation(() => fakeChild(JSON.stringify(score), '', 0));

    const response = await request('job-7');
    expect(response.status).toBe(200);
    const body = await response.json();
    expect(body.metrics.frobenius).toEqual([[3]]);
    expect(body.base_error).toContain('ambiguous training base');
    expect(spawnMock).toHaveBeenCalledTimes(1);
    const args = spawnMock.mock.calls[0][1] as string[];
    expect(JSON.parse(args[3])).toEqual({ alpha: 8, use_rslora: false });
  });

  it('keeps the LoRA score when base enrichment fails', async () => {
    const training = makeTraining();
    const jobFolder = path.join(training, 'flower');
    fs.mkdirSync(jobFolder);
    fs.writeFileSync(path.join(jobFolder, 'lora.safetensors'), 'weights');
    fs.writeFileSync(
      path.join(jobFolder, 'config.yaml'),
      [
        'config:',
        '  process:',
        '    - model:',
        '        name_or_path: Tongyi-MAI/Z-Image',
        '        arch: zimage',
        '      network:',
        '        type: lora',
        '        linear_alpha: 4',
        '',
      ].join('\n'),
    );
    state.training = training;
    state.job = { id: 'job-8', name: 'flower' };
    const score = {
      rows: ['layers_0'],
      cols: ['attention_to_q'],
      metrics: { frobenius: [[0]] },
      file: { filename: 'lora.safetensors', path: 'lora', mtime_ms: 1, step: 2, epoch: 0 },
    };
    spawnMock.mockImplementation((_python: string, args: string[]) => {
      if (args[1] === '--base-norms') return fakeChild('', 'base shard is missing\n', 1);
      return fakeChild(JSON.stringify(score), '', 0);
    });

    const response = await request('job-8');
    expect(response.status).toBe(200);
    const body = await response.json();
    expect(body.available).toBe(true);
    expect(body.metrics.frobenius).toEqual([[0]]);
    expect(body.metrics.relative_update).toEqual([[null]]);
    expect(body.base_error).toContain('base shard is missing');
    expect(body.base.reference).toBe('Tongyi-MAI/Z-Image');
    expect(body.base.verified_snapshot).toBe(false);
    expect(body.base.pinned).toBe(false);
  });
});
