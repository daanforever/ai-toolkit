import { spawn } from 'child_process';
import fs from 'fs';
import path from 'path';
import type { LoadedJobConfig } from '../../cron/loadJobConfig';

/** flower.safetensors (210 modules, 70MB) scores in ~0.25s. 60s covers larger checkpoints. */
export const HEATMAP_TIMEOUT_MS = 60_000;
export const HEATMAP_RESPONSE_RESERVE_MS = 2_000;
const MIN_ENRICHMENT_MS = 1_000;
const NORM_EPS = 1e-12;
const SUPPORTED_ARCH = new Set(['zimage', 'zimage_diffsynth']);
const SCALE_TYPES = new Set(['lora', 'peft']);

export function pickLatestSafetensors(jobFolder: string): string | null {
  if (!fs.existsSync(jobFolder)) return null;
  let latest: { file: string; mtime: number } | null = null;
  for (const name of fs.readdirSync(jobFolder)) {
    if (!name.endsWith('.safetensors')) continue;
    const file = path.join(jobFolder, name);
    const stats = fs.statSync(file);
    if (!stats.isFile()) continue;
    if (latest == null || stats.mtimeMs > latest.mtime) {
      latest = { file, mtime: stats.mtimeMs };
    }
  }
  return latest == null ? null : latest.file;
}

export function enrichmentBudget(elapsedMs: number): number {
  return Math.max(0, HEATMAP_TIMEOUT_MS - elapsedMs - HEATMAP_RESPONSE_RESERVE_MS);
}

export function relativePercent(frobenius: number | null, baseNorm: number | null): number | null {
  if (frobenius == null || baseNorm == null) return null;
  if (!Number.isFinite(frobenius) || !Number.isFinite(baseNorm) || !(baseNorm > NORM_EPS)) return null;
  const value = (100 * frobenius) / baseNorm;
  return Number.isFinite(value) ? value : null;
}

export interface HeatmapScaleSpec {
  alpha: number;
  use_rslora: boolean;
}

export interface HeatmapBaseMeta {
  reference: string;
  source: 'name_or_path' | 'sampling_name_or_path';
  config_source: 'yaml' | 'database';
  pinned: boolean;
  verified_snapshot: boolean;
  path: string | null;
}

export interface HeatmapBaseSelection {
  spec: { reference: string; revision: string | null; arch: string } | null;
  meta: HeatmapBaseMeta | null;
  scale: HeatmapScaleSpec | null;
  error: string | null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

function nonemptyString(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed === '' ? null : trimmed;
}

function isLocalReference(reference: string): boolean {
  return path.win32.isAbsolute(reference) || path.posix.isAbsolute(reference) || /^[a-zA-Z]:[\\/]/.test(reference);
}

function readScale(network: unknown): HeatmapScaleSpec | null {
  if (!isRecord(network)) return null;
  const type = typeof network.type === 'string' ? network.type.toLowerCase() : '';
  if (!SCALE_TYPES.has(type)) return null;
  const alpha = network.linear_alpha;
  if (typeof alpha !== 'number' || !Number.isFinite(alpha) || alpha < 0) return null;
  const kwargs = network.network_kwargs;
  let useRslora = false;
  if (isRecord(kwargs) && 'use_rslora' in kwargs) {
    if (typeof kwargs.use_rslora !== 'boolean') return null;
    useRslora = kwargs.use_rslora;
  }
  return { alpha, use_rslora: useRslora };
}

export function selectHeatmapBase(loaded: LoadedJobConfig): HeatmapBaseSelection {
  const process = loaded.document.config?.process?.[0];
  if (!isRecord(process)) {
    return { spec: null, meta: null, scale: null, error: 'Job config is missing config.process[0]' };
  }
  const scale = readScale(process.network);
  const model = process.model;
  const train = isRecord(process.train) ? process.train : {};
  if (!isRecord(model)) {
    return { spec: null, meta: null, scale, error: 'Job config is missing model' };
  }
  const arch = nonemptyString(model.arch);
  if (arch == null || !SUPPORTED_ARCH.has(arch)) {
    return { spec: null, meta: null, scale, error: `base norms are not supported for arch ${arch ?? 'unknown'}` };
  }
  const teacher = train.turbo_teacher_weight;
  const turboLora = train.turbo_lora;
  if (teacher != null && typeof teacher !== 'boolean') {
    return { spec: null, meta: null, scale, error: 'turbo_teacher_weight is not a boolean' };
  }
  if (turboLora != null && typeof turboLora !== 'boolean') {
    return { spec: null, meta: null, scale, error: 'turbo_lora is not a boolean' };
  }
  if (teacher === true && turboLora === true) {
    return {
      spec: null,
      meta: null,
      scale,
      error: 'ambiguous training base: turbo_teacher_weight and turbo_lora are both true',
    };
  }
  if (
    nonemptyString(model.assistant_lora_path) ||
    nonemptyString(model.accuracy_recovery_adapter) ||
    (typeof model.qtype === 'string' && model.qtype.includes('|'))
  ) {
    return {
      spec: null,
      meta: null,
      scale,
      error: 'base norms are not read when an assistant LoRA or accuracy recovery adapter changes the base weights',
    };
  }
  const source = teacher === true ? 'sampling_name_or_path' : 'name_or_path';
  const reference = nonemptyString(model[source]);
  if (reference == null) {
    const error =
      teacher === true
        ? 'turbo_teacher_weight=true but sampling_name_or_path is missing'
        : 'model.name_or_path is missing';
    return { spec: null, meta: null, scale, error };
  }
  const revision = nonemptyString(model.revision);
  const pinned = revision != null;
  const meta: HeatmapBaseMeta = {
    reference,
    source,
    config_source: loaded.source,
    pinned,
    verified_snapshot: loaded.source === 'yaml' && (pinned || isLocalReference(reference)),
    path: null,
  };
  return {
    spec: { reference, revision, arch },
    meta,
    scale,
    error: null,
  };
}

function matrixSize(payload: Record<string, unknown>): { rows: number; cols: number } | null {
  const rows = payload.rows;
  const cols = payload.cols;
  if (!Array.isArray(rows) || !Array.isArray(cols) || rows.length === 0 || cols.length === 0) return null;
  return { rows: rows.length, cols: cols.length };
}

function isNumberMatrix(value: unknown, rows: number, cols: number): value is (number | null)[][] {
  if (!Array.isArray(value) || value.length !== rows) return false;
  return value.every(
    row =>
      Array.isArray(row) &&
      row.length === cols &&
      row.every(cell => cell == null || (typeof cell === 'number' && Number.isFinite(cell))),
  );
}

function sameLabels(payload: Record<string, unknown>, norms: Record<string, unknown>): boolean {
  const rows = payload.rows;
  const cols = payload.cols;
  const normRows = norms.rows;
  const normCols = norms.cols;
  if (!Array.isArray(rows) || !Array.isArray(cols) || !Array.isArray(normRows) || !Array.isArray(normCols)) return false;
  if (rows.length !== normRows.length || cols.length !== normCols.length) return false;
  return rows.every((row, index) => row === normRows[index]) && cols.every((col, index) => col === normCols[index]);
}

export function blankMatrix(rows: number, cols: number): null[][] {
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => null));
}

export function withBaseUnavailable(
  payload: Record<string, unknown>,
  error: string,
  meta: HeatmapBaseMeta | null,
): Record<string, unknown> {
  const size = matrixSize(payload);
  const metrics = isRecord(payload.metrics) ? { ...payload.metrics } : {};
  const next: Record<string, unknown> = {
    ...payload,
    metrics,
    base: meta,
    base_error: error,
  };
  if (size) {
    const blank = blankMatrix(size.rows, size.cols);
    metrics.relative_update = blank;
    next.base_rms = blank;
  }
  return next;
}

export function applyBaseNorms(
  payload: Record<string, unknown>,
  norms: Record<string, unknown>,
  meta: HeatmapBaseMeta | null,
): Record<string, unknown> {
  const basePath = typeof norms.base_path === 'string' ? norms.base_path : null;
  const base = meta ? { ...meta, path: basePath } : null;
  if (typeof norms.base_error === 'string' && norms.base_error !== '') {
    return withBaseUnavailable(payload, norms.base_error, base);
  }
  const size = matrixSize(payload);
  const metrics = isRecord(payload.metrics) ? payload.metrics : null;
  const frobenius = metrics?.frobenius;
  if (
    !size ||
    !sameLabels(payload, norms) ||
    !isNumberMatrix(norms.base_norm, size.rows, size.cols) ||
    !isNumberMatrix(norms.base_rms, size.rows, size.cols) ||
    !isNumberMatrix(frobenius, size.rows, size.cols)
  ) {
    return withBaseUnavailable(payload, 'base norm matrix does not match the LoRA heatmap', base);
  }
  const relative = frobenius.map((row, rowIndex) =>
    row.map((value, colIndex) => relativePercent(value, (norms.base_norm as (number | null)[][])[rowIndex][colIndex])),
  );
  return {
    ...payload,
    metrics: { ...metrics, relative_update: relative },
    base_rms: norms.base_rms,
    base,
    base_error: null,
  };
}

function runHeatmapChild(
  pythonPath: string,
  toolkitRoot: string,
  args: string[],
  timeoutMs: number,
  timeoutMessage: string,
): Promise<Record<string, unknown>> {
  const script = path.join(toolkitRoot, 'toolkit', 'lora_heatmap.py');
  if (!fs.existsSync(script)) {
    return Promise.reject(new Error(`lora_heatmap.py not found at ${script}`));
  }

  return new Promise((resolve, reject) => {
    const child = spawn(pythonPath, [script, ...args], {
      cwd: toolkitRoot,
      windowsHide: true,
      env: {
        ...process.env,
        CUDA_VISIBLE_DEVICES: '-1',
        PYTHONIOENCODING: 'utf-8',
      },
    });

    let stdout = '';
    let stderr = '';
    let settled = false;
    const finish = (settle: () => void) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      settle();
    };
    const timer = setTimeout(() => {
      child.kill();
      finish(() => reject(new Error(timeoutMessage)));
    }, timeoutMs);

    child.stdout.on('data', (chunk: Buffer | string) => {
      stdout += typeof chunk === 'string' ? chunk : chunk.toString('utf8');
    });
    child.stderr.on('data', (chunk: Buffer | string) => {
      stderr += typeof chunk === 'string' ? chunk : chunk.toString('utf8');
    });
    child.on('error', error => {
      finish(() => reject(error));
    });
    child.on('close', code => {
      finish(() => {
        if (code !== 0) {
          reject(new Error(stderr.trim() || `heatmap exited with code ${code}`));
          return;
        }
        let parsed: unknown;
        try {
          parsed = JSON.parse(stdout);
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          reject(new Error(`heatmap returned invalid JSON: ${message}`));
          return;
        }
        if (parsed == null || typeof parsed !== 'object' || Array.isArray(parsed)) {
          reject(new Error('heatmap returned a non-object JSON value'));
          return;
        }
        resolve(parsed as Record<string, unknown>);
      });
    });
  });
}

export function runLoraHeatmap(
  pythonPath: string,
  toolkitRoot: string,
  filePath: string,
  options?: { scaleJson?: string; timeoutMs?: number },
): Promise<Record<string, unknown>> {
  const timeoutMs = options?.timeoutMs ?? HEATMAP_TIMEOUT_MS;
  const args = [filePath];
  if (options?.scaleJson) {
    args.push('--scale-json', options.scaleJson);
  }
  return runHeatmapChild(
    pythonPath,
    toolkitRoot,
    args,
    timeoutMs,
    `heatmap timed out after ${timeoutMs}ms`,
  );
}

export function runLoraBaseNorms(
  pythonPath: string,
  toolkitRoot: string,
  filePath: string,
  specJson: string,
  timeoutMs: number,
): Promise<Record<string, unknown>> {
  return runHeatmapChild(
    pythonPath,
    toolkitRoot,
    ['--base-norms', filePath, specJson],
    timeoutMs,
    `base enrichment timed out after ${timeoutMs}ms`,
  );
}

export function canEnrich(budgetMs: number): boolean {
  return budgetMs >= MIN_ENRICHMENT_MS;
}
