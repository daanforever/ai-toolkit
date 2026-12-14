import { describe, expect, it } from 'vitest';
import { heatmapWatchActions } from '@/hooks/useJobHeatmap';

describe('heatmapWatchActions', () => {
  it('loads immediately when the tab opens and polls only while training', () => {
    expect(heatmapWatchActions(null, { jobID: 'job', status: 'running' })).toEqual({
      reset: true,
      fetch: 'now',
      poll: true,
    });
    expect(heatmapWatchActions(null, { jobID: 'job', status: 'stopped' })).toEqual({
      reset: true,
      fetch: 'now',
      poll: false,
    });
  });

  it('fetches once more when training leaves the running state and then stops polling', () => {
    expect(
      heatmapWatchActions({ jobID: 'job', status: 'running' }, { jobID: 'job', status: 'stopped' }),
    ).toEqual({ reset: false, fetch: 'final', poll: false });
  });

  it('resets when the job changes and does not request while the same stopped job stays open', () => {
    expect(
      heatmapWatchActions({ jobID: 'old', status: 'running' }, { jobID: 'new', status: 'stopped' }),
    ).toEqual({ reset: true, fetch: 'now', poll: false });
    expect(
      heatmapWatchActions({ jobID: 'job', status: 'stopped' }, { jobID: 'job', status: 'stopped' }),
    ).toEqual({ reset: false, fetch: 'none', poll: false });
  });
});
