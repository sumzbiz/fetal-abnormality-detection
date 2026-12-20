// Typed access to the local backend (same origin; nothing leaves this computer).

export interface ClassInfo {
  folder: string;
  display_name: string;
}

export interface Health {
  status: "ok" | "models_missing";
  app_version?: string;
  model_version?: string;
  arch?: string;
  arch_display_name?: string;
  plane_check_version?: string;
  plane_type_version?: string | null;
  plane_type_test_accuracy?: number | null;
  temperature?: number;
  referral_threshold?: number;
  plane_threshold?: number;
  dataset_pictures?: number | null;
  classes?: ClassInfo[];
  store_uploads?: boolean;
  max_upload_mb?: number;
  model_dir?: string;
}

export interface Score {
  folder: string;
  display_name: string;
  probability: number;
}

export interface Referral {
  refer: boolean;
  headline: string;
  reason: string;
  threshold: number;
}

export interface PipelineStats {
  original_width: number;
  original_height: number;
  scan_area_share: number;
  text_share_of_scan: number;
  colour_share_of_scan: number;
  model_input_size: number;
}

export interface ReportDetails {
  patient_reference?: string;
  gestational_age?: string;
  scan_date?: string;
  sonographer?: string;
}

export interface Prediction {
  id: string;
  created_at: string;
  file: { name: string | null; size: number; format: string; sha256: string };
  accepted: boolean;
  rejection_reason: string | null;
  plane_check: { brain_probability: number | null; threshold: number };
  suggestion: Score | null;
  top3: Score[];
  scores: Score[];
  referral: Referral | null;
  plane_type: Score[] | null;
  pipeline: {
    images: { original?: string | null; found?: string | null; model_input?: string | null };
    stats: PipelineStats;
  } | null;
  images: { scan: string | null; heatmap: string | null; overlay: string | null };
  explain: { cam_inside_scan: number | null };
  timings_ms: Record<string, number>;
  model: {
    version: string;
    arch: string;
    display_name: string;
    temperature: number;
    referral_threshold: number;
    plane_type_version?: string | null;
  };
  disclaimer: string;
}

export interface HistoryItem {
  id: string;
  created_at: string;
  file_name: string | null;
  file_sha256: string;
  file_format: string | null;
  file_size: number | null;
  accepted: boolean;
  rejection_reason: string | null;
  plane_brain_probability: number | null;
  top_class: string | null;
  top_display_name: string | null;
  top_probability: number | null;
  top3: Score[] | null;
  referred: boolean | null;
  referral_reason: string | null;
  model_version: string | null;
  timings: Record<string, number> | null;
  plane_type: string | null;
  plane_type_probability: number | null;
  clinician_decision: Decision | null;
  clinician_name: string | null;
  clinician_notes: string | null;
  decided_at: string | null;
  report_available: boolean;
}

export interface HistoryResponse {
  items: HistoryItem[];
  stats: { analyses: number; accepted: number; referred: number; decided: number };
}

export interface Sample {
  file: string;
  label: string;
  kind: "brain" | "other";
  note?: string;
}

export type Decision = "agree" | "disagree" | "uncertain";

// Report JSON files are passed through unchanged; see scripts/*.py for their contents.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Json = any;

export interface ModelInfo {
  version: Health | null;
  test: Json | null;
  validation: Json | null;
  selection: Json | null;
  calibration: Json | null;
  threshold: Json | null;
  plane_check: Json | null;
  plane_type_val: Json | null;
  plane_type_test: Json | null;
  latency: Json | null;
  dataset: Json | null;
  plane_dataset: Json | null;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError(0, "The FetalScan Check server is not running. Start it with start.bat, then try again.");
  }
  if (!res.ok) {
    let detail = `The server answered ${res.status}.`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => request<Health>("/api/health"),
  predict: (file: File) => {
    const form = new FormData();
    form.append("file", file, file.name);
    return request<Prediction>("/api/predict", { method: "POST", body: form });
  },
  decide: (id: string, decision: Decision, clinician_name: string, notes: string) =>
    request<HistoryItem>(`/api/predictions/${id}/decision`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        decision,
        clinician_name: clinician_name.trim() || null,
        notes: notes.trim() || null,
      }),
    }),
  history: (limit = 200) => request<HistoryResponse>(`/api/history?limit=${limit}`),
  modelInfo: () => request<ModelInfo>("/api/model-info"),
  samples: () => request<{ samples: Sample[] }>("/api/samples"),
  sampleFile: async (sample: Sample): Promise<File> => {
    const res = await fetch(`/api/samples/${encodeURIComponent(sample.file)}`);
    if (!res.ok) throw new ApiError(res.status, "Could not load the sample image.");
    const blob = await res.blob();
    return new File([blob], sample.file, { type: blob.type || "image/png" });
  },
  reportUrl: (id: string, download = false) => `/api/report/${id}${download ? "?download=true" : ""}`,
  // Patient details go in the request body, never in the address, and are not stored.
  reportWithDetails: async (id: string, details: ReportDetails): Promise<Blob> => {
    let res: Response;
    try {
      res = await fetch(`/api/report/${id}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(details),
      });
    } catch {
      throw new ApiError(0, "The FetalScan Check server is not running. Start it with start.bat, then try again.");
    }
    if (!res.ok) throw new ApiError(res.status, res.status === 404 ? "This analysis is no longer available." : `The server answered ${res.status}.`);
    return res.blob();
  },
};

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

export function pct(p: number | null | undefined, digits = 0): string {
  if (p === null || p === undefined || Number.isNaN(p)) return "–";
  return `${(p * 100).toFixed(digits)}%`;
}
