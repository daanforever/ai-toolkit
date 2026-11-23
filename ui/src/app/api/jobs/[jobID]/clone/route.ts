import { NextRequest, NextResponse } from 'next/server';
import { PrismaClient } from '@prisma/client';
import { getTrainingFolder } from '@/server/settings';
import { CloneJobError, cloneJob } from '@/server/cloneJob';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
export const maxDuration = 3600;

const prisma = new PrismaClient();

export async function POST(_request: NextRequest, { params }: { params: { jobID: string } }) {
  const { jobID } = await params;
  try {
    const created = await cloneJob(prisma, await getTrainingFolder(), jobID);
    return NextResponse.json(created);
  } catch (error) {
    if (error instanceof CloneJobError) {
      return NextResponse.json({ error: error.message }, { status: error.status });
    }
    console.error(error);
    return NextResponse.json({ error: 'Failed to clone job' }, { status: 500 });
  }
}
