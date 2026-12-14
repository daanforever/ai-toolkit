import { NextRequest, NextResponse } from 'next/server';
import { PrismaClient } from '@prisma/client';
import path from 'path';
import { JobConfigError, loadJobConfig } from '../../../../../../cron/loadJobConfig';
import { getTrainingFolder } from '@/server/settings';
import {
  applyBaseNorms,
  canEnrich,
  enrichmentBudget,
  pickLatestSafetensors,
  runLoraBaseNorms,
  runLoraHeatmap,
  selectHeatmapBase,
  withBaseUnavailable,
} from '@/server/jobHeatmap';
import { TOOLKIT_ROOT, resolveVenvPython } from '@/paths';

export const runtime = 'nodejs';
export const maxDuration = 60;

const prisma = new PrismaClient();

export async function GET(_request: NextRequest, { params }: { params: { jobID: string } }) {
  const { jobID } = await params;

  const job = await prisma.job.findUnique({
    where: { id: jobID },
  });
  if (!job) {
    return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  }

  const trainingFolder = await getTrainingFolder();
  const jobFolder = path.join(trainingFolder, job.name);
  const filePath = pickLatestSafetensors(jobFolder);
  if (!filePath) {
    return NextResponse.json({ available: false });
  }

  const started = Date.now();
  const python = resolveVenvPython(TOOLKIT_ROOT);
  let configError: string | null = null;
  let selection: ReturnType<typeof selectHeatmapBase> | null = null;
  try {
    selection = selectHeatmapBase(loadJobConfig(jobFolder, job.job_config ?? ''));
  } catch (error) {
    if (!(error instanceof JobConfigError)) throw error;
    configError = error.message;
  }

  try {
    const payload = await runLoraHeatmap(python, TOOLKIT_ROOT, filePath, {
      scaleJson: selection?.scale ? JSON.stringify(selection.scale) : undefined,
    });
    if (configError || selection == null || selection.error || selection.spec == null || selection.meta == null) {
      const reason = configError ?? selection?.error ?? 'base checkpoint was not configured';
      return NextResponse.json({ ...withBaseUnavailable(payload, reason, selection?.meta ?? null), available: true });
    }
    const budget = enrichmentBudget(Date.now() - started);
    if (!canEnrich(budget)) {
      return NextResponse.json({
        ...withBaseUnavailable(payload, 'no time left to read base weights', selection.meta),
        available: true,
      });
    }
    try {
      const norms = await runLoraBaseNorms(python, TOOLKIT_ROOT, filePath, JSON.stringify(selection.spec), budget);
      return NextResponse.json({ ...applyBaseNorms(payload, norms, selection.meta), available: true });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      return NextResponse.json({ ...withBaseUnavailable(payload, message, selection.meta), available: true });
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
