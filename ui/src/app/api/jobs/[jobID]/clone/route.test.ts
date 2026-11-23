import fs from 'fs';
import os from 'os';
import path from 'path';
import { NextRequest } from 'next/server';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { parseJobConfigYaml } from '../../../../../../cron/loadJobConfig';
import { planSafetensorRenames } from '@/server/cloneJob';

type StoredJob = {
  id: string;
  name: string;
  gpu_ids: string;
  job_config: string;
  step: number;
  status: string;
  queue_position: number;
};

const state = vi.hoisted(() => ({
  jobs: [] as StoredJob[],
  training: '',
  failNames: new Set<string>(),
}));

vi.mock('@prisma/client', () => ({
  PrismaClient: class {
    job = {
      findUnique: async ({ where }: { where: { id: string } }) => state.jobs.find(job => job.id === where.id) ?? null,
      findMany: async () => state.jobs.map(job => ({ name: job.name })),
      aggregate: async () => ({
        _max: {
          queue_position: state.jobs.reduce<number | null>(
            (max, job) => (max === null ? job.queue_position : Math.max(max, job.queue_position)),
            null,
          ),
        },
      }),
      create: async ({
        data,
      }: {
        data: {
          name: string;
          gpu_ids: string;
          job_config: string;
          step: number;
          status: string;
          queue_position: number;
        };
      }) => {
        if (state.jobs.some(job => job.name === data.name) || state.failNames.has(data.name)) {
          state.failNames.delete(data.name);
          const error = new Error('Unique constraint') as Error & { code: string };
          error.code = 'P2002';
          throw error;
        }
        const created: StoredJob = {
          id: `job-${state.jobs.length + 1}`,
          ...data,
        };
        state.jobs.push(created);
        return created;
      },
    };
  },
}));

vi.mock('@/server/settings', () => ({
  getTrainingFolder: async () => state.training,
}));

import { POST } from '@/app/api/jobs/[jobID]/clone/route';

const roots: string[] = [];

function makeTraining(): string {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'clone-job-'));
  roots.push(root);
  state.training = root;
  return root;
}

function jobConfig(name: string, marker?: string): string {
  return JSON.stringify({
    job: 'extension',
    config: {
      name,
      ...(marker ? { marker } : {}),
      process: [{ type: 'diffusion_trainer' }],
    },
  });
}

function addJob(overrides: Partial<StoredJob> & { name: string }): StoredJob {
  const job: StoredJob = {
    id: overrides.id ?? `job-${state.jobs.length + 1}`,
    name: overrides.name,
    gpu_ids: overrides.gpu_ids ?? '0',
    job_config: overrides.job_config ?? jobConfig(overrides.name, 'db'),
    step: overrides.step ?? 0,
    status: overrides.status ?? 'stopped',
    queue_position: overrides.queue_position ?? 0,
  };
  state.jobs.push(job);
  return job;
}

function writeFile(folder: string, relativePath: string, contents: string): void {
  const full = path.join(folder, relativePath);
  fs.mkdirSync(path.dirname(full), { recursive: true });
  fs.writeFileSync(full, contents);
}

function snapshot(folder: string): Record<string, string> {
  const files: Record<string, string> = {};
  if (!fs.existsSync(folder)) return files;
  const walk = (dir: string) => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else {
        files[path.relative(folder, full).replace(/\\/g, '/')] = fs.readFileSync(full, 'utf8');
      }
    }
  };
  walk(folder);
  return files;
}

function post(jobID: string): Promise<Response> {
  return POST(new NextRequest(`http://localhost/api/jobs/${jobID}/clone`, { method: 'POST' }), {
    params: Promise.resolve({ jobID }) as unknown as { jobID: string },
  });
}

afterEach(() => {
  state.jobs = [];
  state.training = '';
  state.failNames = new Set();
  while (roots.length > 0) {
    const root = roots.pop();
    if (root) fs.rmSync(root, { recursive: true, force: true });
  }
});

describe('POST /api/jobs/:id/clone', () => {
  it('copies the folder, renames root checkpoints, and records a stopped job', async () => {
    const root = makeTraining();
    const source = addJob({
      id: 'job-flower',
      name: 'flower',
      gpu_ids: '1',
      step: 7,
      status: 'completed',
      queue_position: 2500,
      job_config: jobConfig('flower', 'db'),
    });
    const folder = path.join(root, 'flower');
    writeFile(
      folder,
      'config.yaml',
      ['job: extension', 'config:', '  name: flower', '  marker: yaml', '  process:', '    - type: diffusion_trainer', ''].join(
        '\n',
      ),
    );
    writeFile(
      folder,
      '.job_config.json',
      JSON.stringify(
        {
          job: 'extension',
          config: {
            name: 'flower',
            process: [{ type: 'diffusion_trainer', sqlite_db_path: 'KEEP' }],
          },
        },
        null,
        2,
      ),
    );
    writeFile(folder, 'log.txt', 'log');
    writeFile(folder, 'samples/a.png', 'png');
    writeFile(folder, 'flower.safetensors', 'base');
    writeFile(folder, 'flower_01.safetensors', 'already');
    writeFile(folder, 'flower_000000250.safetensors', 'step');
    writeFile(folder, 'flower_LoRA_000000001.safetensors', 'lora');
    writeFile(folder, 'flowerpot.safetensors', 'pot');
    writeFile(folder, 'CRITIC_flower_000000250.safetensors', 'critic');
    writeFile(folder, 'nested/flower_000000250.safetensors', 'nested');
    const before = snapshot(folder);

    const response = await post(source.id);
    expect(response.status).toBe(200);
    const created = await response.json();

    expect(created.id).not.toBe(source.id);
    expect(created.name).toBe('flower_01');
    expect(created.status).toBe('stopped');
    expect(created.step).toBe(7);
    expect(created.gpu_ids).toBe('1');
    expect(created.queue_position).toBe(3500);
    expect(JSON.parse(created.job_config)).toMatchObject({
      config: { name: 'flower_01', marker: 'yaml' },
    });
    expect(snapshot(folder)).toEqual(before);
    expect(state.jobs[0]).toMatchObject({ id: source.id, name: 'flower', status: 'completed', job_config: source.job_config });

    const copy = path.join(root, 'flower_01');
    expect(snapshot(copy)).toMatchObject({
      'log.txt': 'log',
      'samples/a.png': 'png',
      'flower_01.safetensors': 'base',
      'flower_01_01.safetensors': 'already',
      'flower_01_000000250.safetensors': 'step',
      'flower_01_LoRA_000000001.safetensors': 'lora',
      'flowerpot.safetensors': 'pot',
      'CRITIC_flower_000000250.safetensors': 'critic',
      'nested/flower_000000250.safetensors': 'nested',
    });
    expect(parseJobConfigYaml(fs.readFileSync(path.join(copy, 'config.yaml'), 'utf8')).config).toMatchObject({
      name: 'flower_01',
      marker: 'yaml',
    });
    expect(JSON.parse(fs.readFileSync(path.join(copy, '.job_config.json'), 'utf8'))).toMatchObject({
      config: { name: 'flower_01', process: [{ sqlite_db_path: 'KEEP' }] },
    });
  });

  it('uses the next _NN suffix when the previous copy exists as a row or a directory', async () => {
    const root = makeTraining();
    const source = addJob({ name: 'flower' });
    const first = await post(source.id);
    expect((await first.json()).name).toBe('flower_01');

    fs.mkdirSync(path.join(root, 'flower_02'));
    const second = await post(source.id);
    expect(second.status).toBe(200);
    expect((await second.json()).name).toBe('flower_03');
  });

  it('increments a trailing number and keeps its padding', async () => {
    makeTraining();
    const cases: [string, string][] = [
      ['flower_01', 'flower_02'],
      ['flower_009', 'flower_010'],
      ['flower_99', 'flower_100'],
      ['flower2', 'flower3'],
    ];
    for (const [sourceName, expected] of cases) {
      const source = addJob({ name: sourceName });
      const response = await post(source.id);
      expect(response.status).toBe(200);
      expect((await response.json()).name).toBe(expected);
    }
  });

  it('skips an incremented name that is already taken', async () => {
    makeTraining();
    addJob({ name: 'flower_02' });
    const source = addJob({ name: 'flower_01' });
    const response = await post(source.id);
    expect(response.status).toBe(200);
    expect((await response.json()).name).toBe('flower_03');
  });

  it('returns 409 when the next 999 incremented names are taken', async () => {
    const root = makeTraining();
    const source = addJob({ name: 'flower_01' });
    for (let step = 1; step <= 999; step += 1) {
      addJob({ name: `flower_${String(1 + step).padStart(2, '0')}` });
    }
    const response = await post(source.id);
    expect(response.status).toBe(409);
    expect(fs.readdirSync(root)).toEqual([]);
    expect(state.jobs.some(job => job.name === 'flower_1000')).toBe(true);
    expect(state.jobs.some(job => job.name === 'flower_1001')).toBe(false);
  });

  it('creates a row without a folder when the source folder is missing', async () => {
    const root = makeTraining();
    const source = addJob({ name: 'flower', gpu_ids: '2', step: 4 });
    const response = await post(source.id);
    expect(response.status).toBe(200);
    const created = await response.json();
    expect(created.name).toBe('flower_01');
    expect(created.gpu_ids).toBe('2');
    expect(created.step).toBe(4);
    expect(created.status).toBe('stopped');
    expect(fs.existsSync(path.join(root, 'flower_01'))).toBe(false);
  });

  it('copies a running job and leaves the source running', async () => {
    const root = makeTraining();
    const source = addJob({ name: 'flower', status: 'running' });
    writeFile(path.join(root, 'flower'), 'flower_000000250.safetensors', 'step');
    const before = snapshot(path.join(root, 'flower'));
    const response = await post(source.id);
    expect(response.status).toBe(200);
    const created = await response.json();
    expect(created.name).toBe('flower_01');
    expect(created.status).toBe('stopped');
    expect(snapshot(path.join(root, 'flower'))).toEqual(before);
    expect(fs.readFileSync(path.join(root, 'flower_01', 'flower_01_000000250.safetensors'), 'utf8')).toBe('step');
    expect(state.jobs.find(job => job.id === source.id)?.status).toBe('running');
  });

  it('returns 404 when the job does not exist', async () => {
    makeTraining();
    const response = await post('missing');
    expect(response.status).toBe(404);
  });

  it('rejects an invalid config.yaml before creating a copy', async () => {
    const root = makeTraining();
    const source = addJob({ name: 'flower' });
    const folder = path.join(root, 'flower');
    writeFile(folder, 'config.yaml', '');
    writeFile(folder, 'log.txt', 'log');
    const response = await post(source.id);
    expect(response.status).toBe(400);
    expect(fs.readdirSync(root)).toEqual(['flower']);
    expect(fs.readFileSync(path.join(folder, 'log.txt'), 'utf8')).toBe('log');
    expect(state.jobs).toHaveLength(1);
  });

  it('removes the copied folder when .job_config.json is invalid', async () => {
    const root = makeTraining();
    const source = addJob({ name: 'flower' });
    const folder = path.join(root, 'flower');
    writeFile(
      folder,
      'config.yaml',
      ['job: extension', 'config:', '  name: flower', '  process:', '    - type: diffusion_trainer', ''].join('\n'),
    );
    writeFile(folder, '.job_config.json', 'not-json');
    const before = snapshot(folder);
    const response = await post(source.id);
    expect(response.status).toBe(400);
    expect(fs.readdirSync(root)).toEqual(['flower']);
    expect(snapshot(folder)).toEqual(before);
    expect(state.jobs).toHaveLength(1);
  });

  it('drops a copy whose name loses a unique-constraint race and uses the next name', async () => {
    const root = makeTraining();
    const source = addJob({ name: 'flower' });
    writeFile(path.join(root, 'flower'), 'log.txt', 'log');
    state.failNames.add('flower_01');
    const response = await post(source.id);
    expect(response.status).toBe(200);
    expect((await response.json()).name).toBe('flower_02');
    expect(fs.existsSync(path.join(root, 'flower_01'))).toBe(false);
    expect(fs.readFileSync(path.join(root, 'flower_02', 'log.txt'), 'utf8')).toBe('log');
  });
});

describe('planSafetensorRenames', () => {
  it('rejects two checkpoints that would land on the same final name', () => {
    expect(() => planSafetensorRenames(['a.safetensors', 'a.safetensors'], 'a', 'a_01')).toThrow(
      /Checkpoint rename collision/,
    );
  });
});
