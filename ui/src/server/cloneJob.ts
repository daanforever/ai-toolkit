import { randomBytes } from 'crypto';
import fs from 'fs';
import path from 'path';
import { PrismaClient } from '@prisma/client';
import {
  JobConfigDocument,
  JobConfigError,
  loadJobConfig,
  writeJobConfigYamlIfPresent,
} from '../../cron/loadJobConfig';

const MAX_CLONE_NAMES = 999;
const SAFETENSORS_EXT = '.safetensors';

export class CloneJobError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'CloneJobError';
    this.status = status;
  }
}

export function cloneNameCandidates(sourceName: string): string[] {
  const trailingNumber = /^(.*?)(\d+)$/.exec(sourceName);
  const names: string[] = [];
  if (trailingNumber) {
    const prefix = trailingNumber[1];
    const width = trailingNumber[2].length;
    const start = Number(trailingNumber[2]);
    if (!Number.isSafeInteger(start)) {
      return names;
    }
    for (let step = 1; step <= MAX_CLONE_NAMES; step += 1) {
      const value = start + step;
      if (!Number.isSafeInteger(value)) {
        break;
      }
      names.push(prefix + String(value).padStart(width, '0'));
    }
    return names;
  }
  for (let step = 1; step <= MAX_CLONE_NAMES; step += 1) {
    names.push(`${sourceName}_${String(step).padStart(2, '0')}`);
  }
  return names;
}

export function renamedSafetensor(filename: string, oldName: string, newName: string): string | null {
  if (!filename.endsWith(SAFETENSORS_EXT)) {
    return null;
  }
  const stem = filename.slice(0, -SAFETENSORS_EXT.length);
  if (stem !== oldName && !stem.startsWith(`${oldName}_`)) {
    return null;
  }
  return `${newName}${stem.slice(oldName.length)}${SAFETENSORS_EXT}`;
}

export function planSafetensorRenames(
  filenames: readonly string[],
  oldName: string,
  newName: string,
): { from: string; to: string }[] {
  const planned: { from: string; to: string }[] = [];
  const targets = new Set<string>();
  for (const filename of filenames) {
    const to = renamedSafetensor(filename, oldName, newName);
    if (to === null) {
      continue;
    }
    if (targets.has(to)) {
      throw new CloneJobError(`Checkpoint rename collision: ${to}`, 409);
    }
    targets.add(to);
    planned.push({ from: filename, to });
  }
  return planned;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function isEnoent(error: unknown): boolean {
  return isRecord(error) && error.code === 'ENOENT';
}

function isAlreadyExists(error: unknown): boolean {
  return isRecord(error) && (error.code === 'EEXIST' || error.code === 'ERR_FS_CP_EEXIST');
}

function isUniqueConstraint(error: unknown): boolean {
  return isRecord(error) && error.code === 'P2002';
}

function removeFolder(folder: string): void {
  fs.rmSync(folder, { recursive: true, force: true });
}

function renameJobConfigJson(filePath: string, newName: string): void {
  let stat: fs.Stats;
  try {
    stat = fs.lstatSync(filePath);
  } catch (error) {
    if (isEnoent(error)) {
      return;
    }
    throw error;
  }
  if (!stat.isFile()) {
    throw new JobConfigError('.job_config.json is not a file');
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(fs.readFileSync(filePath, 'utf8'));
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new JobConfigError(`Invalid .job_config.json: ${message}`);
  }
  if (!isRecord(parsed) || !isRecord(parsed.config)) {
    throw new JobConfigError('.job_config.json is missing config');
  }
  parsed.config.name = newName;
  fs.writeFileSync(filePath, `${JSON.stringify(parsed, null, 2)}\n`);
}

function renameRootSafetensors(folder: string, oldName: string, newName: string): void {
  const filenames = fs.readdirSync(folder).filter(filename => fs.lstatSync(path.join(folder, filename)).isFile());
  const planned = planSafetensorRenames(filenames, oldName, newName);
  if (planned.length === 0) {
    return;
  }
  // A new name can still be another matched source name, so move every file aside before publishing the final names.
  const token = randomBytes(8).toString('hex');
  const staged: { temp: string; to: string }[] = [];
  for (let index = 0; index < planned.length; index += 1) {
    const temp = path.join(folder, `.clone-${token}-${index}.tmp`);
    fs.renameSync(path.join(folder, planned[index].from), temp);
    staged.push({ temp, to: path.join(folder, planned[index].to) });
  }
  for (const item of staged) {
    fs.renameSync(item.temp, item.to);
  }
}

function takenNames(trainingRoot: string, jobNames: string[]): Set<string> {
  const taken = new Set(jobNames);
  if (!fs.existsSync(trainingRoot)) {
    return taken;
  }
  for (const entry of fs.readdirSync(trainingRoot)) {
    taken.add(entry);
  }
  return taken;
}

export async function cloneJob(prisma: PrismaClient, trainingRoot: string, jobID: string) {
  const job = await prisma.job.findUnique({
    where: { id: jobID },
  });
  if (!job) {
    throw new CloneJobError('Job not found', 404);
  }

  const sourceFolder = path.join(trainingRoot, job.name);
  const sourceExists = fs.existsSync(sourceFolder);
  let baseDocument: JobConfigDocument;
  try {
    baseDocument = loadJobConfig(sourceFolder, job.job_config).document;
  } catch (error) {
    if (error instanceof JobConfigError) {
      throw new CloneJobError(error.message, 400);
    }
    throw error;
  }

  const existing = await prisma.job.findMany({ select: { name: true } });
  const taken = takenNames(
    trainingRoot,
    existing.map(row => row.name),
  );
  const highestQueuePosition = await prisma.job.aggregate({
    _max: { queue_position: true },
  });
  const queuePosition = (highestQueuePosition._max.queue_position || 0) + 1000;

  for (const candidate of cloneNameCandidates(job.name)) {
    const destination = path.join(trainingRoot, candidate);
    if (taken.has(candidate) || fs.existsSync(destination)) {
      continue;
    }

    if (sourceExists) {
      try {
        await fs.promises.cp(sourceFolder, destination, { recursive: true, errorOnExist: true });
      } catch (error) {
        if (isAlreadyExists(error)) {
          continue;
        }
        if (fs.existsSync(destination)) {
          removeFolder(destination);
        }
        throw error;
      }
    }

    const document = JSON.parse(JSON.stringify(baseDocument)) as JobConfigDocument;
    document.config.name = candidate;
    try {
      if (sourceExists) {
        writeJobConfigYamlIfPresent(destination, document);
        renameJobConfigJson(path.join(destination, '.job_config.json'), candidate);
        renameRootSafetensors(destination, job.name, candidate);
      }
      return await prisma.job.create({
        data: {
          name: candidate,
          gpu_ids: job.gpu_ids,
          job_config: JSON.stringify(document),
          step: job.step,
          status: 'stopped',
          queue_position: queuePosition,
        },
      });
    } catch (error) {
      if (sourceExists) {
        removeFolder(destination);
      }
      if (isUniqueConstraint(error)) {
        continue;
      }
      if (error instanceof CloneJobError) {
        throw error;
      }
      if (error instanceof JobConfigError) {
        throw new CloneJobError(error.message, 400);
      }
      throw error;
    }
  }

  throw new CloneJobError(`No free name for a clone of ${job.name}`, 409);
}
