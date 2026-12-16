export type Severity = "minor" | "moderate" | "severe";

export interface Detection {
  class_id: number;
  label: "pothole" | "crack" | string;
  confidence: number;
  severity: Severity;
  mask_area_pct: number;
  bbox: [number, number, number, number];
  bbox_norm: [number, number, number, number];
  polygon: [number, number][];
}

export interface PredictResponse {
  filename: string | null;
  latitude: number | null;
  longitude: number | null;
  image_width: number;
  image_height: number;
  inference_ms: number;
  count: number;
  overall_severity: Severity | null;
  detections: Detection[];
  annotated_image_base64: string | null;
}

export interface RoadReport {
  id: string;
  defect_type: string;
  severity: Severity;
  confidence: number;
  mask_area_pct: number;
  latitude: number;
  longitude: number;
  image_url: string;
  detections: Detection[];
  created_at: string;
}

export interface HealthStatus {
  status: string;
  model_loaded: boolean;
  weights_path: string;
  cuda_available: boolean;
  device: string;
  gpu_name: string | null;
  torch_version: string;
  cuda_version: string | null;
  reports_count: number;
  dedup_distance_m: number;
  dedup_cooldown_sec: number;
}

export interface QueuedOfflineReport {
  id: string;
  imageDataUrl: string;
  latitude: number;
  longitude: number;
  conf: number;
  blurPrivacy: boolean;
  createdAt: string;
  defectHint: string;
}

