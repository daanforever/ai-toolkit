import { EventEmitter } from 'events';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { LoadedJobConfig } from '../../cron/loadJobConfig';

const spawnMock = vi.hoisted(() => vi.fn());

vi.mock('child_process', () => ({
  spawn: (...args: unknown[]) => spawnMock(...args),
}));

import {
  applyBaseNorms,
  enrichmentBudget,
  relativePercent,
  runLoraBaseNorms,
  selectHeatmapBase,
} from '@/server/jobHeatmap';
import { TOOLKIT_ROOT, resolveVenvPython } from '@/paths';

function loaded(process: Record<string, unknown>, source: LoadedJobConfig['source'] = 'yaml'): LoadedJobConfig {
  return { source, document: { config: { process: [process] } } };
}

function model(extra: Record<string, unknown> = {}) {
  return {
    model: {
      name_or_path: 'D:/models/z-image',
      arch: 'zimage',
      ...extra,
    },
    network: { type: 'lora', linear_alpha: 16 },
  };
}

afterEach(() => {
  spawnMock.mockReset();
});

describe('selectHeatmapBase', () => {
  it('reads a local yaml checkpoint as a verified path and keeps rsLoRA scale', () => {
    const selection = selectHeatmapBase(
      loaded({
        ...model(),
        network: { type: 'lora', linear_alpha: 16, network_kwargs: { use_rslora: true } },
      }),
    );
    expect(selection.error).toBeNull();
    expect(selection.spec?.reference).toBe('D:/models/z-image');
    expect(selection.meta?.verified_snapshot).toBe(true);
    expect(selection.meta?.pinned).toBe(false);
    expect(selection.scale).toEqual({ alpha: 16, use_rslora: true });
  });

  it('labels an unpinned hub id as an unverified configured base', () => {
    const selection = selectHeatmapBase(
      loaded(model({ name_or_path: 'Tongyi-MAI/Z-Image' }), 'database'),
    );
    expect(selection.meta?.verified_snapshot).toBe(false);
    expect(selection.meta?.pinned).toBe(false);
    expect(selection.meta?.config_source).toBe('database');
  });

  it('pins a recorded revision', () => {
    const selection = selectHeatmapBase(loaded(model({ revision: 'abc123' })));
    expect(selection.spec?.revision).toBe('abc123');
    expect(selection.meta?.pinned).toBe(true);
    expect(selection.meta?.verified_snapshot).toBe(true);
  });

  it('uses the sampling checkpoint when turbo teacher training is the only base', () => {
    const selection = selectHeatmapBase(
      loaded({
        model: {
          name_or_path: 'Tongyi-MAI/Z-Image',
          sampling_name_or_path: 'Tongyi-MAI/Z-Image-Turbo',
          arch: 'zimage_diffsynth',
        },
        train: { turbo_teacher_weight: true, turbo_lora: false },
      }),
    );
    expect(selection.error).toBeNull();
    expect(selection.spec).toEqual({
      reference: 'Tongyi-MAI/Z-Image-Turbo',
      revision: null,
      arch: 'zimage_diffsynth',
    });
    expect(selection.meta?.source).toBe('sampling_name_or_path');
  });

  it('keeps the main checkpoint when turbo_lora trains that model', () => {
    const selection = selectHeatmapBase(
      loaded({
        ...model({ sampling_name_or_path: 'Tongyi-MAI/Z-Image-Turbo' }),
        train: { turbo_lora: true },
      }),
    );
    expect(selection.error).toBeNull();
    expect(selection.spec?.reference).toBe('D:/models/z-image');
    expect(selection.meta?.source).toBe('name_or_path');
  });

  it('does not choose a base when the two turbo modes are combined', () => {
    const selection = selectHeatmapBase(
      loaded({
        ...model({ sampling_name_or_path: 'Tongyi-MAI/Z-Image-Turbo' }),
        train: { turbo_teacher_weight: true, turbo_lora: true },
      }),
    );
    expect(selection.spec).toBeNull();
    expect(selection.error).toContain('ambiguous training base');
    expect(selection.scale).toEqual({ alpha: 16, use_rslora: false });
  });

  it('skips base norms when an adapter changes the original weights', () => {
    const assistant = selectHeatmapBase(loaded(model({ assistant_lora_path: 'D:/assistant.safetensors' })));
    const recovery = selectHeatmapBase(loaded(model({ qtype: 'qfloat8|D:/ara.safetensors' })));
    expect(assistant.error).toContain('assistant LoRA');
    expect(recovery.error).toContain('accuracy recovery');
    expect(assistant.scale).toEqual({ alpha: 16, use_rslora: false });
  });

  it('rejects an unsupported arch and an unreliable scale flag', () => {
    const arch = selectHeatmapBase(loaded(model({ arch: 'flux' })));
    expect(arch.error).toContain('not supported for arch flux');
    const scale = selectHeatmapBase(
      loaded({
        ...model(),
        network: { type: 'lora', linear_alpha: 4, network_kwargs: { use_rslora: 'yes' } },
      }),
    );
    expect(scale.error).toBeNull();
    expect(scale.scale).toBeNull();
  });
});

describe('relativePercent', () => {
  it('returns zero for a zero update and null for a missing or zero base', () => {
    expect(relativePercent(0, 2)).toBe(0);
    expect(relativePercent(1, 4)).toBe(25);
    expect(relativePercent(null, 4)).toBeNull();
    expect(relativePercent(1, 0)).toBeNull();
    expect(relativePercent(1, 1e-13)).toBeNull();
    expect(relativePercent(Number.NaN, 1)).toBeNull();
  });

  it('leaves the original score usable when the norm matrix does not match', () => {
    const payload = {
      rows: ['layers_0'],
      cols: ['attention_to_q'],
      metrics: { frobenius: [[2]] },
    };
    const merged = applyBaseNorms(
      payload,
      { base_error: null, base_path: 'D:/base', rows: ['layers_1'], cols: ['attention_to_q'], base_norm: [[4]], base_rms: [[1]] },
      {
        reference: 'D:/base',
        source: 'name_or_path',
        config_source: 'yaml',
        pinned: false,
        verified_snapshot: true,
        path: null,
      },
    );
    expect(merged.base_error).toContain('does not match');
    expect((merged.metrics as { frobenius: number[][] }).frobenius).toEqual([[2]]);
    expect((merged.metrics as { relative_update: null[][] }).relative_update).toEqual([[null]]);
  });
});

describe('enrichmentBudget', () => {
  it('reserves time to return the LoRA score', () => {
    expect(enrichmentBudget(0)).toBe(58_000);
    expect(enrichmentBudget(59_000)).toBe(0);
  });
});

describe('runLoraBaseNorms', () => {
  it('reports an enrichment timeout without waiting for the score timeout', async () => {
    const child = new EventEmitter() as EventEmitter & {
      stdout: EventEmitter;
      stderr: EventEmitter;
      kill: ReturnType<typeof vi.fn>;
    };
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.kill = vi.fn();
    spawnMock.mockImplementation(() => child);

    const pending = runLoraBaseNorms(resolveVenvPython(TOOLKIT_ROOT), TOOLKIT_ROOT, 'lora.safetensors', '{}', 40);
    await expect(pending).rejects.toThrow('base enrichment timed out after 40ms');
    expect(child.kill).toHaveBeenCalled();
  });
});
