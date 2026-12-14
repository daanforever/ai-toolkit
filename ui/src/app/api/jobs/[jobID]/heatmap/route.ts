import { NextRequest, NextResponse } from 'next/server';
import { PrismaClient } from '@prisma/client';
import path from 'path';
import { getTrainingFolder } from '@/server/settings';
import { readLatestLoRAHeatmap } from '@/server/jobHeatmap';

export const runtime = 'nodejs';
export const maxDuration = 30;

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
  const result = readLatestLoRAHeatmap(jobFolder);
  if (result.kind === 'none') {
    return NextResponse.json({ available: false });
  }
  if (result.kind === 'missing') {
    return NextResponse.json({ available: false, reason: 'no_heatmap' });
  }
  if (result.kind === 'failed') {
    return NextResponse.json({ error: result.message }, { status: 500 });
  }
  return NextResponse.json({ ...result.body, available: true });
}
