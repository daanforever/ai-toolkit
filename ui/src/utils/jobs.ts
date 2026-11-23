import axios from 'axios';
import { JobConfig } from '@/types';
import { Job } from '@prisma/client';
import { apiClient } from '@/utils/api';

export const startJob = (jobID: string) => {
  return new Promise<void>((resolve, reject) => {
    apiClient
      .get(`/api/jobs/${jobID}/start`)
      .then(res => res.data)
      .then(data => {
        console.log('Job started:', data);
        resolve();
      })
      .catch(error => {
        console.error('Error starting job:', error);
        reject(error);
      });
  });
};

export const stopJob = (jobID: string) => {
  return new Promise<void>((resolve, reject) => {
    apiClient
      .get(`/api/jobs/${jobID}/stop`)
      .then(res => res.data)
      .then(data => {
        console.log('Job stopped:', data);
        resolve();
      })
      .catch(error => {
        console.error('Error stopping job:', error);
        reject(error);
      });
  });
};

export async function cloneJob(jobID: string): Promise<{ id: string }> {
  try {
    const res = await apiClient.post<{ id: string }>(`/api/jobs/${jobID}/clone`);
    return res.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      const message = error.response?.data?.error;
      if (typeof message === 'string' && message.length > 0) {
        throw new Error(message);
      }
    }
    throw new Error('Failed to clone job');
  }
}

export const deleteJob = (jobID: string) => {
  return new Promise<void>((resolve, reject) => {
    apiClient
      .get(`/api/jobs/${jobID}/delete`)
      .then(res => res.data)
      .then(data => {
        console.log('Job deleted:', data);
        resolve();
      })
      .catch(error => {
        console.error('Error deleting job:', error);
        reject(error);
      });
  });
};

export const resetJob = (jobID: string) => {
  return new Promise<void>((resolve, reject) => {
    apiClient
      .get(`/api/jobs/${jobID}/reset`)
      .then(res => res.data)
      .then(data => {
        console.log('Job reset:', data);
        resolve();
      })
      .catch(error => {
        console.error('Error resetting job:', error);
        reject(error);
      });
  });
};

export const clearSamplesAndLossLog = (jobID: string) => {
  return new Promise<void>((resolve, reject) => {
    apiClient
      .get(`/api/jobs/${jobID}/clear-samples-and-log`)
      .then(res => res.data)
      .then(data => {
        console.log('Samples and loss log cleared:', data);
        resolve();
      })
      .catch(error => {
        console.error('Error clearing samples and loss log:', error);
        reject(error);
      });
  });
};

export const markJobAsStopped = (jobID: string) => {
  return new Promise<void>((resolve, reject) => {
    apiClient
      .get(`/api/jobs/${jobID}/mark_stopped`)
      .then(res => res.data)
      .then(data => {
        console.log('Job marked as stopped:', data);
        resolve();
      })
      .catch(error => {
        console.error('Error marking job as stopped:', error);
        reject(error);
      });
  });
};

export const getJobConfig = (job: Job) => {
  return JSON.parse(job.job_config) as JobConfig;
};

const decimalPlaces = (n: number): number => {
  const text = Math.abs(n).toString();
  const exp = /^(\d+)(?:\.(\d+))?e([+-]?\d+)$/i.exec(text);
  if (exp) {
    const frac = exp[2]?.length ?? 0;
    return Math.max(0, frac - Number(exp[3]));
  }
  const dot = text.indexOf('.');
  return dot === -1 ? 0 : text.length - dot - 1;
};

export const adjustJobLr = async (job: Job, delta: number): Promise<void> => {
  const jobConfig = getJobConfig(job);
  const currentLr = jobConfig.config.process[0].train.lr;
  if (typeof currentLr !== 'number' || !Number.isFinite(currentLr)) {
    throw new Error('Current LR is not a finite number');
  }
  const sum = currentLr + delta;
  if (!Number.isFinite(sum)) {
    throw new Error('Adjusted LR must be a positive finite number');
  }
  const places = Math.max(decimalPlaces(currentLr), decimalPlaces(delta));
  const newLr = Number(sum.toFixed(places));
  if (!Number.isFinite(newLr) || newLr <= 0) {
    throw new Error('Adjusted LR must be a positive finite number');
  }
  jobConfig.config.process[0].train.lr = newLr;
  await apiClient.post('/api/jobs', {
    id: job.id,
    name: job.name,
    gpu_ids: job.gpu_ids,
    job_config: jobConfig,
  });
  await apiClient.patch(`/api/jobs/${job.id}/runtime-config`, { lr: newLr });
};

export const getAvaliableJobActions = (job: Job) => {
  const jobConfig = getJobConfig(job);
  const isStopping = job.stop && job.status === 'running';
  const canDelete = ['queued', 'completed', 'stopped', 'error'].includes(job.status) && !isStopping;
  const canEdit = ['queued', 'completed', 'stopped', 'error'].includes(job.status) && !isStopping;
  const canRemoveFromQueue = job.status === 'queued';
  const canStop = job.status === 'running' && !isStopping;
  let canStart = ['stopped', 'error'].includes(job.status) && !isStopping;
  const canReset = ['completed', 'stopped', 'error'].includes(job.status) && !isStopping;
  // can resume if more steps were added
  if (job.status === 'completed' && jobConfig.config.process[0].train.steps > job.step && !isStopping) {
    canStart = true;
  }
  return { canDelete, canEdit, canStop, canStart, canRemoveFromQueue, canReset };
};

export const getNumberOfSamples = (job: Job) => {
  const jobConfig = getJobConfig(job);
  return jobConfig.config.process[0].sample?.prompts?.length || 0;
};

export const getTotalSteps = (job: Job) => {
  const jobConfig = getJobConfig(job);
  return jobConfig.config.process[0].train.steps;
};
