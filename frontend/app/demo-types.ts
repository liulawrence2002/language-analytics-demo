import type { DemoModelId } from "./florence-content";

export type TaskGroup = "Understanding" | "Grounding" | "Reading";
export type ModelState = "not_downloaded" | "idle" | "loading" | "ready" | "error";
export type ResultKind =
  | "text"
  | "bboxes"
  | "quad_boxes"
  | "classification"
  | "fill_mask"
  | "zero_shot";

export interface RuntimeModelSpec {
  id: DemoModelId;
  repo_id: string;
  label: string;
  provider: string;
  summary: string;
  capability_label: string;
  demo_kind: string;
  modality: string;
  source_url: string;
  docs_url: string | null;
  supports_default_image: boolean;
  supports_file_upload: boolean;
  requires_task_catalog: boolean;
  requires_text_input: boolean;
  requires_candidate_labels: boolean;
  requires_mask_token: boolean;
  default_threshold: number | null;
  state: ModelState;
  error: string | null;
  cached: boolean;
  current: boolean;
  device: string;
  dtype: string;
  download_on_demand: boolean;
}

export interface TaskSpec {
  id: string;
  label: string;
  description: string;
  group: TaskGroup;
  result_kind: "text" | "bboxes" | "quad_boxes";
  prompt_preview: string;
  result_shape: string;
  requires_text_input: boolean;
  input_label: string | null;
  input_placeholder: string | null;
  sample_input: string | null;
  docs_url: string;
  model_card_url: string;
  model_id: DemoModelId;
}

export interface TaskCatalogResponse {
  model: RuntimeModelSpec;
  tasks: TaskSpec[];
  sources: {
    transformers_docs: string;
    model_card: string;
  };
}

export interface ModelCatalogResponse {
  models: RuntimeModelSpec[];
  default_image: {
    exists: boolean;
    filename: string;
  };
}

export interface HealthPayload {
  status: string;
  runtime: {
    device: string;
    dtype: string;
    download_on_demand: boolean;
    current_loaded_model_id: DemoModelId | null;
  };
  models: RuntimeModelSpec[];
  default_image: {
    exists: boolean;
    filename: string;
  };
}

export interface ResultGroup {
  label: string;
  bbox?: number[];
  bboxes?: number[][];
  quad_box?: number[];
  score?: number;
}

export interface AnalysisEntry {
  label?: string;
  score?: number;
  sequence?: string;
  bbox?: number[];
  quad_box?: number[];
}

export interface AnalysisResult {
  kind: ResultKind;
  text: string | null;
  labels: string[];
  scores: number[];
  bboxes: number[][];
  quad_boxes: number[][];
  groups: ResultGroup[];
  entries: AnalysisEntry[];
  raw: unknown;
}

export interface AnalysisResponse {
  model: RuntimeModelSpec;
  task: TaskSpec | null;
  image: {
    width: number;
    height: number;
    source: string;
    filename: string | null;
  } | null;
  result: AnalysisResult;
}
