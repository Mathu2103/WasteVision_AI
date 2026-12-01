export interface HealthResponse {
  status: 'ok' | 'error' | 'loading' | 'disconnected';
  message?: string;
  latency?: number;
  checkedAt?: string;
}

export type WasteClass = 'cardboard' | 'glass' | 'metal' | 'paper' | 'plastic' | 'trash';

export interface ClassCategoryInfo {
  id: WasteClass;
  name: string;
  description: string;
  color: string;
  recyclable: boolean;
}

export interface UploadedFile {
  file: File;
  previewUrl: string;
  name: string;
  sizeFormatted: string;
  sizeBytes?: number;
}

export interface ModelStatusResponse {
  status: 'ready' | 'unavailable' | 'loading' | 'error';
  model_name?: string;
  device?: string | null;
  classes?: string[] | null;
  num_classes?: number | null;
  checkpoint_loaded?: boolean;
  message?: string | null;
}

export interface PredictionResult {
  id?: number;
  filename?: string;
  predicted_class: WasteClass;
  confidence: number;
  probabilities: Record<WasteClass, number>;
  device?: string;
  inference_time_ms?: number;
}

export interface HistoryRecord {
  id: number;
  filename: string;
  predicted_class: WasteClass;
  confidence: number;
  probabilities: Record<WasteClass, number>;
  created_at: string;
}

export interface DeleteHistoryResponse {
  success: boolean;
  id: number;
  message?: string;
}
