import {
  HealthResponse,
  ModelStatusResponse,
  PredictionResult,
  HistoryRecord,
  DeleteHistoryResponse,
} from '../types';

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  import.meta.env.VITE_API_URL ||
  'http://localhost:8000'
).replace(/\/+$/, '');

/**
 * Checks FastAPI server liveness (GET /api/health)
 */
export async function checkBackendHealth(): Promise<HealthResponse> {
  const startTime = performance.now();
  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 4000);

    const response = await fetch(`${API_BASE_URL}/api/health`, {
      method: 'GET',
      headers: { 'Accept': 'application/json' },
      signal: controller.signal,
    });

    clearTimeout(timeoutId);
    const latency = Math.round(performance.now() - startTime);

    if (!response.ok) {
      return {
        status: 'error',
        message: `HTTP ${response.status}: ${response.statusText}`,
        latency,
        checkedAt: new Date().toLocaleTimeString(),
      };
    }

    const data = await response.json();
    if (data.status === 'ok') {
      return {
        status: 'ok',
        latency,
        checkedAt: new Date().toLocaleTimeString(),
      };
    }

    return {
      status: 'error',
      message: 'Unexpected health response format',
      latency,
      checkedAt: new Date().toLocaleTimeString(),
    };
  } catch (err: unknown) {
    const latency = Math.round(performance.now() - startTime);
    const msg = err instanceof Error ? err.message : 'Unknown network error';
    return {
      status: 'disconnected',
      message: msg.includes('abort') ? 'Connection timed out' : 'Backend unreachable (check port 8000)',
      latency,
      checkedAt: new Date().toLocaleTimeString(),
    };
  }
}

/**
 * Checks AI Model readiness and accelerator status (GET /api/model/status)
 */
export async function getModelStatus(): Promise<ModelStatusResponse> {
  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 4000);

    const response = await fetch(`${API_BASE_URL}/api/model/status`, {
      method: 'GET',
      headers: { 'Accept': 'application/json' },
      signal: controller.signal,
    });

    clearTimeout(timeoutId);

    if (!response.ok) {
      return {
        status: 'unavailable',
        checkpoint_loaded: false,
        message: `HTTP ${response.status}: Failed to reach model status endpoint`,
      };
    }

    const data: ModelStatusResponse = await response.json();
    return data;
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : 'Network error';
    return {
      status: 'error',
      checkpoint_loaded: false,
      message: msg.includes('abort') ? 'Model check timed out' : 'Cannot connect to model status service',
    };
  }
}

/**
 * Uploads an image to the trained WasteCNN for classification (POST /api/predict)
 * Uses native FormData so the browser automatically computes the boundary header.
 */
export async function predictWaste(file: File): Promise<PredictionResult> {
  const formData = new FormData();
  formData.append('file', file);

  const response = await fetch(`${API_BASE_URL}/api/predict`, {
    method: 'POST',
    body: formData,
    // Do NOT set Content-Type header manually; browser automatically adds boundary!
  });

  if (!response.ok) {
    let errorDetail = 'Classification failed';
    try {
      const errorJson = await response.json();
      if (typeof errorJson.detail === 'string') {
        errorDetail = errorJson.detail;
      } else if (errorJson.detail?.message) {
        errorDetail = errorJson.detail.message;
      } else if (errorJson.message) {
        errorDetail = errorJson.message;
      }
    } catch {
      errorDetail = `HTTP ${response.status}: ${response.statusText}`;
    }
    throw new Error(errorDetail);
  }

  const result: PredictionResult = await response.json();
  return result;
}

/**
 * Retrieves recent waste classification history from SQLite (GET /api/history)
 */
export async function getPredictionHistory(limit: number = 20): Promise<HistoryRecord[]> {
  const response = await fetch(`${API_BASE_URL}/api/history?limit=${limit}`, {
    method: 'GET',
    headers: { 'Accept': 'application/json' },
  });

  if (!response.ok) {
    throw new Error(`Failed to load history (HTTP ${response.status})`);
  }

  const records: HistoryRecord[] = await response.json();
  return records;
}

/**
 * Deletes a classification record from SQLite history (DELETE /api/history/{id})
 */
export async function deletePredictionRecord(id: number): Promise<DeleteHistoryResponse> {
  const response = await fetch(`${API_BASE_URL}/api/history/${id}`, {
    method: 'DELETE',
    headers: { 'Accept': 'application/json' },
  });

  if (!response.ok) {
    let errorDetail = 'Failed to delete record';
    try {
      const errorJson = await response.json();
      if (typeof errorJson.detail === 'string') {
        errorDetail = errorJson.detail;
      }
    } catch {
      errorDetail = `HTTP ${response.status}: ${response.statusText}`;
    }
    throw new Error(errorDetail);
  }

  const data: DeleteHistoryResponse = await response.json();
  return data;
}
