'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import axios from 'axios';
import { apiClient } from '@/utils/api';

export const HEATMAP_POLL_MS = 5000;

export interface HeatmapFileInfo {
  filename: string;
  path: string;
  mtime_ms: number;
  step: number | null;
  epoch: number | null;
}

export interface HeatmapBaseInfo {
  reference: string;
  path: string | null;
  source: 'name_or_path' | 'sampling_name_or_path';
  config_source: 'loaded_weights' | 'yaml' | 'database';
  pinned: boolean;
  verified_snapshot: boolean;
}

export interface HeatmapData {
  available: boolean;
  reason?: 'no_heatmap';
  file?: HeatmapFileInfo;
  rows?: string[];
  cols?: string[];
  metrics?: Record<string, (number | null)[][]>;
  base_rms?: (number | null)[][];
  base?: HeatmapBaseInfo | null;
  base_error?: string | null;
}

export type HeatmapStatus = 'idle' | 'loading' | 'success' | 'error';

export interface HeatmapWatch {
  jobID: string;
  status: string;
}

export interface HeatmapWatchAction {
  reset: boolean;
  fetch: 'now' | 'final' | 'none';
  poll: boolean;
}

export function heatmapWatchActions(prev: HeatmapWatch | null, next: HeatmapWatch): HeatmapWatchAction {
  if (prev == null || prev.jobID !== next.jobID) {
    return { reset: true, fetch: 'now', poll: next.status === 'running' };
  }
  if (prev.status === 'running' && next.status !== 'running') {
    return { reset: false, fetch: 'final', poll: false };
  }
  if (next.status === 'running') {
    return { reset: false, fetch: 'none', poll: true };
  }
  return { reset: false, fetch: 'none', poll: false };
}

function errorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const data = error.response?.data;
    if (data && typeof data === 'object' && 'error' in data && typeof (data as { error: unknown }).error === 'string') {
      return (data as { error: string }).error;
    }
    return error.message;
  }
  if (error instanceof Error) return error.message;
  return 'Failed to load heatmap';
}

export default function useJobHeatmap(jobID: string, jobStatus: string) {
  const [data, setData] = useState<HeatmapData | null>(null);
  const [status, setStatus] = useState<HeatmapStatus>('loading');
  const [error, setError] = useState<string | null>(null);
  const generation = useRef(0);
  const inFlight = useRef(false);
  const followUp = useRef<boolean | null>(null);
  const hasPayload = useRef(false);
  const watch = useRef<HeatmapWatch | null>(null);
  const loadRef = useRef<(background: boolean) => void>(() => undefined);

  const load = useCallback(
    (background: boolean) => {
      if (!jobID) return;
      if (inFlight.current) {
        if (followUp.current !== false) followUp.current = background;
        return;
      }
      inFlight.current = true;
      const gen = generation.current;
      if (!background) {
        hasPayload.current = false;
        setData(null);
        setError(null);
        setStatus('loading');
      }
      apiClient
        .get<HeatmapData>(`/api/jobs/${jobID}/heatmap`)
        .then(response => {
          if (gen !== generation.current) return;
          hasPayload.current = true;
          setData(response.data);
          setStatus('success');
          setError(null);
        })
        .catch(err => {
          if (gen !== generation.current) return;
          const serverAnswered = axios.isAxiosError(err) && err.response != null;
          if (!serverAnswered && background && hasPayload.current) return;
          hasPayload.current = false;
          setData(null);
          setStatus('error');
          setError(errorMessage(err));
        })
        .finally(() => {
          inFlight.current = false;
          const next = followUp.current;
          followUp.current = null;
          if (next != null) loadRef.current(next);
        });
    },
    [jobID],
  );
  loadRef.current = load;

  useEffect(() => {
    const action = heatmapWatchActions(watch.current, { jobID, status: jobStatus });
    watch.current = { jobID, status: jobStatus };
    if (action.reset) {
      generation.current += 1;
      hasPayload.current = false;
      setData(null);
      setError(null);
      setStatus('loading');
    }
    if (action.fetch === 'now') load(false);
    else if (action.fetch === 'final') load(true);
    if (!action.poll) return undefined;
    const timer = setInterval(() => load(true), HEATMAP_POLL_MS);
    return () => clearInterval(timer);
  }, [jobID, jobStatus, load]);

  return { data, status, error };
}
