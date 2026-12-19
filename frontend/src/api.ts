export interface SystemInfo {
  platform: string;
  python_version: string;
  torch_version: string;
  cuda_available: boolean;
  cpu_count: number;
  torch_num_threads: number;
  free_disk_bytes: number;
  available_ram_bytes: number | null;
  process_rss_bytes: number | null;
  loaded_model: string | null;
  loaded_source: string | null;
  loaded_adapter: string | null;
  project_root: string;
  unavailable_techniques: Array<{ technique: string; status: string; reason: string }>;
}

export interface ModelsResponse {
  loaded_model: string | null;
  loaded_source: string | null;
  loaded_adapter: string | null;
  hf_cached_models: Array<{
    repo_id: string;
    cache_path: string;
    total_bytes: number;
    has_weights: boolean;
    has_config: boolean;
    has_tokenizer: boolean;
  }>;
  gpt_checkpoints: Array<{
    model_id: string;
    source: string;
    path: string;
    size_bytes: number;
    checkpoints: string[];
  }>;
  lora_adapters: Array<{
    name: string;
    path: string;
    size_bytes: number;
    base_model?: string;
    trainable_pct?: number;
  }>;
  gguf_models: Array<{ name: string; path: string; size_bytes: number }>;
  llama_cli_found: string | null;
}

export interface ExperimentRun {
  run_id: string;
  name: string;
  model_type: string;
  device: string;
  duration_s: number;
  dataset_version: string;
  tokenizer_version: string;
  mlflow_run_id: string | null;
  metrics: Record<string, number>;
  loss_curve: Array<{
    step: number;
    train_loss?: number | null;
    val_loss?: number | null;
    loss?: number | null;
    lr?: number | null;
    tokens_per_s?: number | null;
  }>;
  subjective_notes: Record<string, string>;
}

export interface GenerateResult {
  model_id: string;
  source: string;
  prompt: string;
  completion: string;
  full_text: string;
  prompt_tokens: number;
  generated_tokens: number;
  elapsed_s: number;
  tokens_per_s: number;
  device: string;
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    let detail = text;
    try {
      const parsed = JSON.parse(text) as { detail?: string };
      if (parsed.detail) detail = parsed.detail;
    } catch {
      // keep raw text
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return (await res.json()) as T;
}

export const api = {
  system: () => fetchJson<SystemInfo>("/api/system"),
  models: () => fetchJson<ModelsResponse>("/api/models"),
  datasets: () => fetchJson<Array<{ name: string; path: string; size_bytes: number; meta: Record<string, unknown> }>>("/api/datasets"),
  tokenizers: () => fetchJson<Array<{ name: string; path: string; vocab_size: number | null; report: Record<string, unknown> }>>("/api/tokenizers"),
  experiments: () => fetchJson<{ runs: ExperimentRun[]; count: number; mlflow_db_exists: boolean }>("/api/experiments"),
  evaluation: () => fetchJson<{
    phase5_comparison: Record<string, unknown> | null;
    phase6_quantization: {
      model_id: string;
      benchmarks: Array<{
        label: string;
        dtype: string;
        backend: string;
        available: boolean;
        state_dict_bytes: number | null;
        ram_bytes: number | null;
        load_time_s: number | null;
        latency_s: number | null;
        tokens_per_s: number | null;
        output_text: string | null;
        error?: string | null;
      }>;
      unavailable_techniques: Array<{ technique: string; status: string; reason: string }>;
    } | null;
    lora_comparison: {
      comparisons: Array<{
        prompt: string;
        base_completion: string;
        tuned_completion: string;
        output_changed: boolean;
        max_logit_delta: number;
      }>;
    } | null;
  }>("/api/evaluation"),
  loadModel: (payload: { model_id: string; source: "hf" | "gpt_checkpoint"; adapter_path?: string | null }) =>
    fetchJson<{ status: string; detail: string; data: Record<string, unknown> }>("/api/models/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, local_files_only: true }),
    }),
  unloadModel: () => fetchJson<{ status: string; detail: string }>("/api/models/unload", { method: "POST" }),
  generate: (payload: { prompt: string; max_new_tokens: number; temperature: number; top_k: number; seed: number }) =>
    fetchJson<GenerateResult>("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
