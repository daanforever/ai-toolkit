import fs from 'fs';
import path from 'path';

const MAX_HEADER_BYTES = 8_000_000;
const HEATMAP_ID = /^[0-9a-fA-F]{32}$/;
const HEATMAP_DIR = '.heatmaps';
const METRIC_KEYS = ['frobenius', 'balance', 'stable_rank', 'effective_rank', 'relative_update'] as const;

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

export interface SavedHeatmapBase {
  reference: string;
  path: string | null;
  source: 'name_or_path' | 'sampling_name_or_path';
  config_source: 'loaded_weights' | 'yaml' | 'database';
  pinned: boolean;
  verified_snapshot: boolean;
}

export type HeatmapRead =
  | { kind: 'none' }
  | { kind: 'missing' }
  | { kind: 'failed'; message: string }
  | { kind: 'ready'; body: Record<string, unknown> };

function isRecord(value: unknown): value is Record<string, unknown> {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

function readSafetensorsHeader(filePath: string): Record<string, unknown> | null {
  let fd: number | null = null;
  try {
    fd = fs.openSync(filePath, 'r');
    const prefix = Buffer.alloc(8);
    if (fs.readSync(fd, prefix, 0, 8, 0) !== 8) return null;
    const length = Number(prefix.readBigUInt64LE(0));
    if (!Number.isSafeInteger(length) || length <= 0 || length > MAX_HEADER_BYTES) return null;
    const raw = Buffer.alloc(length);
    if (fs.readSync(fd, raw, 0, length, 8) !== length) return null;
    const parsed: unknown = JSON.parse(raw.toString('utf8'));
    return isRecord(parsed) ? parsed : null;
  } catch {
    return null;
  } finally {
    if (fd != null) fs.closeSync(fd);
  }
}

function isLoraHeader(header: Record<string, unknown>): boolean {
  return Object.keys(header).some(
    key => key !== '__metadata__' && (key.endsWith('.lora_down.weight') || key.endsWith('.lora_A.weight')),
  );
}

function heatmapId(header: Record<string, unknown>): string | null {
  const meta = header.__metadata__;
  if (!isRecord(meta)) return null;
  const value = meta.aitk_heatmap_id;
  if (typeof value !== 'string' || !HEATMAP_ID.test(value)) return null;
  return value.toLowerCase();
}

function isStringList(value: unknown): value is string[] {
  return Array.isArray(value) && value.length > 0 && value.every(item => typeof item === 'string');
}

function isNumberMatrix(value: unknown, rows: number, cols: number): boolean {
  if (!Array.isArray(value) || value.length !== rows) return false;
  return value.every(
    row =>
      Array.isArray(row) &&
      row.length === cols &&
      row.every(cell => cell == null || (typeof cell === 'number' && Number.isFinite(cell))),
  );
}

function readOptionalNumber(value: unknown): number | null | undefined {
  if (value == null) return null;
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  return undefined;
}

function readBase(value: unknown): SavedHeatmapBase | null | undefined {
  if (value == null) return null;
  if (!isRecord(value)) return undefined;
  const source = value.source;
  const configSource = value.config_source;
  if (source !== 'name_or_path' && source !== 'sampling_name_or_path') return undefined;
  if (configSource !== 'loaded_weights' && configSource !== 'yaml' && configSource !== 'database') return undefined;
  if (typeof value.reference !== 'string') return undefined;
  if (!(value.path == null || typeof value.path === 'string')) return undefined;
  if (typeof value.pinned !== 'boolean' || typeof value.verified_snapshot !== 'boolean') return undefined;
  return {
    reference: value.reference,
    path: value.path == null ? null : value.path,
    source,
    config_source: configSource,
    pinned: value.pinned,
    verified_snapshot: value.verified_snapshot,
  };
}

function normalizeHeatmap(value: unknown, filePath: string, mtimeMs: number): Record<string, unknown> | null {
  if (!isRecord(value) || !isStringList(value.rows) || !isStringList(value.cols) || !isRecord(value.metrics)) return null;
  const rows = value.rows.length;
  const cols = value.cols.length;
  const metrics: Record<string, unknown> = {};
  for (const key of METRIC_KEYS) {
    if (!isNumberMatrix(value.metrics[key], rows, cols)) return null;
    metrics[key] = value.metrics[key];
  }
  if (!isNumberMatrix(value.base_rms, rows, cols)) return null;
  if (!isRecord(value.file)) return null;
  const step = readOptionalNumber(value.file.step);
  const epoch = readOptionalNumber(value.file.epoch);
  if (step === undefined || epoch === undefined) return null;
  const base = readBase(value.base);
  if (base === undefined) return null;
  if (!(value.base_error == null || typeof value.base_error === 'string')) return null;
  return {
    file: {
      filename: path.basename(filePath),
      path: filePath,
      mtime_ms: mtimeMs,
      step,
      epoch,
    },
    rows: value.rows,
    cols: value.cols,
    metrics,
    base_rms: value.base_rms,
    base,
    base_error: value.base_error ?? null,
  };
}

function newestLora(jobFolder: string): string | null {
  if (!fs.existsSync(jobFolder)) return null;
  let chosen: { file: string; mtime: number } | null = null;
  for (const name of fs.readdirSync(jobFolder)) {
    if (!name.endsWith('.safetensors')) continue;
    const file = path.join(jobFolder, name);
    let stats: fs.Stats;
    try {
      stats = fs.statSync(file);
    } catch {
      continue;
    }
    if (!stats.isFile()) continue;
    const header = readSafetensorsHeader(file);
    if (header == null || !isLoraHeader(header)) continue;
    if (chosen == null || stats.mtimeMs > chosen.mtime) {
      chosen = { file, mtime: stats.mtimeMs };
    }
  }
  return chosen == null ? null : chosen.file;
}

export function readLatestLoRAHeatmap(jobFolder: string): HeatmapRead {
  const filePath = newestLora(jobFolder);
  if (filePath == null) return { kind: 'none' };
  const header = readSafetensorsHeader(filePath);
  const saveId = header == null ? null : heatmapId(header);
  if (saveId == null) return { kind: 'missing' };
  const sidecar = path.join(jobFolder, HEATMAP_DIR, `${saveId}.json`);
  if (!fs.existsSync(sidecar)) return { kind: 'missing' };
  let parsed: unknown;
  try {
    parsed = JSON.parse(fs.readFileSync(sidecar, 'utf8'));
  } catch {
    return { kind: 'missing' };
  }
  if (!isRecord(parsed) || parsed.schema !== 1 || !isRecord(parsed.checkpoint)) return { kind: 'missing' };
  if (parsed.checkpoint.save_id !== saveId) return { kind: 'missing' };
  if (typeof parsed.error === 'string' && parsed.error !== '') return { kind: 'failed', message: parsed.error };
  let stats: fs.Stats;
  try {
    stats = fs.statSync(filePath);
  } catch {
    return { kind: 'missing' };
  }
  const body = normalizeHeatmap(parsed.heatmap, filePath, stats.mtimeMs);
  if (body == null) return { kind: 'missing' };
  return { kind: 'ready', body };
}
