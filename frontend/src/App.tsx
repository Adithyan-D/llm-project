import { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  FlaskConical,
  Gauge,
  Hash,
  Layers,
  LayoutDashboard,
  MessageSquare,
  Sliders,
  Sparkles,
} from "lucide-react";
import { api, type ExperimentRun, type GenerateResult, type ModelsResponse, type SystemInfo } from "./api";

const SECTIONS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "datasets", label: "Datasets", icon: Database },
  { id: "tokenizers", label: "Tokenizers", icon: Hash },
  { id: "architecture", label: "Architecture", icon: Layers },
  { id: "training", label: "Training Studio", icon: Activity },
  { id: "models", label: "Models & Registry", icon: Sparkles },
  { id: "lora", label: "LoRA Fine-Tuning", icon: Sliders },
  { id: "experiments", label: "Experiments", icon: FlaskConical },
  { id: "evaluation", label: "Evaluation", icon: BarChart3 },
  { id: "quantization", label: "Quantization", icon: Gauge },
  { id: "playground", label: "Inference Playground", icon: MessageSquare },
  { id: "system", label: "System Information", icon: Cpu },
] as const;

type SectionId = (typeof SECTIONS)[number]["id"];

function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null) return "n/a";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
}

function LossChart({ run }: { run: ExperimentRun }) {
  const pts = run.loss_curve
    .map((p) => ({
      step: p.step,
      y: p.val_loss ?? p.train_loss ?? p.loss ?? null,
    }))
    .filter((p): p is { step: number; y: number } => p.y != null);
  if (pts.length < 2) return <p className="text-sm text-slate-400">Insufficient loss points recorded.</p>;

  const w = 520;
  const h = 160;
  const pad = 28;
  const minX = Math.min(...pts.map((p) => p.step));
  const maxX = Math.max(...pts.map((p) => p.step));
  const minY = Math.min(...pts.map((p) => p.y));
  const maxY = Math.max(...pts.map((p) => p.y));
  const scaleX = (x: number) => pad + ((x - minX) / Math.max(1, maxX - minX)) * (w - pad * 2);
  const scaleY = (y: number) => h - pad - ((y - minY) / Math.max(1e-6, maxY - minY)) * (h - pad * 2);
  const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${scaleX(p.step).toFixed(1)},${scaleY(p.y).toFixed(1)}`).join(" ");

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full max-w-2xl rounded-lg bg-slate-900/70 p-2 border border-slate-800">
      <path d={d} fill="none" stroke="#38bdf8" strokeWidth="2.5" />
      {pts.map((p) => (
        <circle key={p.step} cx={scaleX(p.step)} cy={scaleY(p.y)} r="3" fill="#7dd3fc" />
      ))}
      <text x={pad} y={16} fill="#94a3b8" fontSize="10">max {maxY.toFixed(3)}</text>
      <text x={pad} y={h - 6} fill="#94a3b8" fontSize="10">min {minY.toFixed(3)} · step {minX} → {maxX}</text>
    </svg>
  );
}

export default function App() {
  const [section, setSection] = useState<SectionId>("overview");
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [datasets, setDatasets] = useState<Array<{ name: string; path: string; size_bytes: number; meta: Record<string, unknown> }>>([]);
  const [tokenizers, setTokenizers] = useState<Array<{ name: string; path: string; vocab_size: number | null; report: Record<string, unknown> }>>([]);
  const [experiments, setExperiments] = useState<{ runs: ExperimentRun[]; count: number; mlflow_db_exists: boolean } | null>(null);
  const [evaluation, setEvaluation] = useState<Awaited<ReturnType<typeof api.evaluation>> | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [prompt, setPrompt] = useState("To be, or not to be:");
  const [maxNewTokens, setMaxNewTokens] = useState(20);
  const [temperature, setTemperature] = useState(0.0);
  const [genResult, setGenResult] = useState<GenerateResult | null>(null);
  const [busy, setBusy] = useState(false);

  async function refresh() {
    try {
      setError(null);
      const [sys, mod, ds, tok, exp, ev] = await Promise.all([
        api.system(),
        api.models(),
        api.datasets(),
        api.tokenizers(),
        api.experiments(),
        api.evaluation(),
      ]);
      setSystem(sys);
      setModels(mod);
      setDatasets(ds);
      setTokenizers(tok);
      setExperiments(exp);
      setEvaluation(ev);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  useEffect(() => {
    void refresh();
  }, []);

  async function handleLoad(model_id: string, source: "hf" | "gpt_checkpoint", adapter_path?: string) {
    setBusy(true);
    setError(null);
    try {
      await api.loadModel({ model_id, source, adapter_path: adapter_path ?? null });
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleUnload() {
    setBusy(true);
    setError(null);
    try {
      await api.unloadModel();
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleGenerate() {
    setBusy(true);
    setError(null);
    try {
      const res = await api.generate({ prompt, max_new_tokens: maxNewTokens, temperature, top_k: 40, seed: 42 });
      setGenResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="min-h-screen flex bg-slate-950 text-slate-100">
      <aside className="w-64 shrink-0 border-r border-slate-800 bg-slate-900/60 p-4 flex flex-col gap-1">
        <div className="px-3 py-2 mb-3 border-b border-slate-800">
          <h1 className="text-lg font-bold tracking-tight text-sky-400">LLM Foundry</h1>
          <p className="text-xs text-slate-400">Measured local LLM platform</p>
        </div>
        {SECTIONS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => setSection(id)}
            className={`flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm transition text-left ${
              section === id
                ? "bg-sky-500/20 text-sky-300 border border-sky-500/30"
                : "text-slate-300 hover:bg-slate-800/70 border border-transparent"
            }`}
          >
            <Icon className="w-4 h-4 shrink-0" />
            <span>{label}</span>
          </button>
        ))}
      </aside>

      <main className="flex-1 p-8 overflow-y-auto space-y-6">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-2xl font-semibold">{SECTIONS.find((s) => s.id === section)?.label}</h2>
            <p className="text-xs text-slate-400 mt-0.5">
              All values read live from the FastAPI backend — no simulated results.
            </p>
          </div>
          <button
            onClick={() => void refresh()}
            className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium border border-slate-700"
          >
            Refresh
          </button>
        </div>

        {error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
            {error}
          </div>
        )}

        {section === "overview" && (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              { label: "Loaded Model", value: models?.loaded_model ?? "None" },
              { label: "Datasets", value: String(datasets.length) },
              { label: "Tracked Runs", value: String(experiments?.count ?? 0) },
              { label: "Free Disk", value: formatBytes(system?.free_disk_bytes) },
              { label: "HF Cached Models", value: String(models?.hf_cached_models.filter((m) => m.has_weights).length ?? 0) },
              { label: "GPT Checkpoints", value: String(models?.gpt_checkpoints.length ?? 0) },
              { label: "LoRA Adapters", value: String(models?.lora_adapters.length ?? 0) },
              { label: "MLflow SQLite", value: experiments?.mlflow_db_exists ? "Active" : "Missing" },
            ].map((card) => (
              <div key={card.label} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                <p className="text-xs text-slate-400">{card.label}</p>
                <p className="text-xl font-semibold mt-1 text-slate-100 break-all">{card.value}</p>
              </div>
            ))}
          </div>
        )}

        {section === "datasets" && (
          <div className="space-y-3">
            {datasets.map((d) => (
              <div key={d.name} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                <div className="flex justify-between">
                  <span className="font-semibold text-sky-300">{d.name}</span>
                  <span className="text-xs text-slate-400">{formatBytes(d.size_bytes)}</span>
                </div>
                <p className="text-xs text-slate-400 mt-1">{d.path}</p>
              </div>
            ))}
          </div>
        )}

        {section === "tokenizers" && (
          <div className="space-y-3">
            {tokenizers.map((t) => (
              <div key={t.name} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                <div className="flex justify-between">
                  <span className="font-semibold text-sky-300">{t.name}</span>
                  <span className="text-xs text-slate-400">vocab: {t.vocab_size ?? "n/a"}</span>
                </div>
                <p className="text-xs text-slate-400 mt-1">{t.path}</p>
              </div>
            ))}
          </div>
        )}

        {section === "architecture" && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 space-y-2 text-sm text-slate-300">
            <p><strong>From-scratch GPT:</strong> Pre-LN decoder, learned positional embeddings, causal SDPA (opt-in fused), tied LM head.</p>
            <p><strong>Models verified:</strong> <code>nano-2m</code> (2,001,216 params) and <code>tiny-5m</code> (5,034,240 params).</p>
            <p><strong>Pretrained baseline:</strong> <code>HuggingFaceTB/SmolLM2-360M</code> (361,821,120 params, LlamaForCausalLM).</p>
          </div>
        )}

        {(section === "training" || section === "experiments") && (
          <div className="space-y-5">
            {(experiments?.runs ?? []).map((run) => (
              <div key={run.run_id} className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 space-y-3">
                <div className="flex flex-wrap justify-between gap-2">
                  <div>
                    <h3 className="font-semibold text-sky-300">{run.name}</h3>
                    <p className="text-xs text-slate-400">
                      {run.run_id} · {run.model_type} · {run.device} · {run.duration_s.toFixed(2)}s
                      {run.mlflow_run_id ? ` · MLflow ${run.mlflow_run_id.slice(0, 8)}` : ""}
                    </p>
                  </div>
                </div>
                <LossChart run={run} />
                <div className="flex flex-wrap gap-2">
                  {Object.entries(run.metrics).map(([k, v]) => (
                    <span key={k} className="px-2.5 py-1 rounded-md bg-slate-800 text-xs text-slate-200">
                      {k}: <strong>{typeof v === "number" ? v.toFixed(4) : String(v)}</strong>
                    </span>
                  ))}
                </div>
                {run.subjective_notes?.summary && (
                  <p className="text-xs text-amber-300/90 border-t border-slate-800 pt-2">
                    Subjective note (separate from metrics): {run.subjective_notes.summary}
                  </p>
                )}
              </div>
            ))}
          </div>
        )}

        {section === "models" && models && (
          <div className="space-y-5">
            <div className="flex items-center gap-3">
              <span className="text-sm text-slate-300">Loaded: <strong>{models.loaded_model ?? "None"}</strong></span>
              {models.loaded_model && (
                <button disabled={busy} onClick={() => void handleUnload()} className="px-3 py-1 rounded bg-rose-600/80 hover:bg-rose-600 text-xs">
                  Unload
                </button>
              )}
            </div>
            <div className="grid gap-3">
              {models.gpt_checkpoints.map((c) => (
                <div key={c.model_id} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 flex justify-between items-center">
                  <div>
                    <p className="font-semibold text-sky-300">{c.model_id}</p>
                    <p className="text-xs text-slate-400">From-scratch GPT checkpoint · {formatBytes(c.size_bytes)}</p>
                  </div>
                  <button disabled={busy} onClick={() => void handleLoad(c.model_id, "gpt_checkpoint")} className="px-3 py-1.5 rounded bg-sky-600 hover:bg-sky-500 text-xs font-medium">
                    Load
                  </button>
                </div>
              ))}
              {models.hf_cached_models.map((m) => (
                <div key={m.repo_id} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 flex justify-between items-center">
                  <div>
                    <p className="font-semibold text-sky-300">{m.repo_id}</p>
                    <p className="text-xs text-slate-400">
                      HF cache · {formatBytes(m.total_bytes)} · {m.has_weights ? "weights ready" : "tokenizer only"}
                    </p>
                  </div>
                  {m.has_weights && (
                    <button disabled={busy} onClick={() => void handleLoad(m.repo_id, "hf")} className="px-3 py-1.5 rounded bg-sky-600 hover:bg-sky-500 text-xs font-medium">
                      Load
                    </button>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {section === "lora" && (
          <div className="space-y-4">
            {(models?.lora_adapters ?? []).map((a) => (
              <div key={a.name} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 flex justify-between items-center">
                <div>
                  <p className="font-semibold text-sky-300">{a.name}</p>
                  <p className="text-xs text-slate-400">
                    Base: {a.base_model ?? "unknown"} · Trainable: {a.trainable_pct ?? "n/a"}% · {formatBytes(a.size_bytes)}
                  </p>
                </div>
                {a.base_model && (
                  <button disabled={busy} onClick={() => void handleLoad(a.base_model!, "hf", a.path)} className="px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-xs font-medium">
                    Load Base + Adapter
                  </button>
                )}
              </div>
            ))}
            {evaluation?.lora_comparison && (
              <div className="space-y-3">
                <h3 className="text-sm font-semibold text-slate-200">Base vs LoRA-Tuned Comparison</h3>
                {evaluation.lora_comparison.comparisons.map((c) => (
                  <div key={c.prompt} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 text-xs space-y-1.5">
                    <p className="font-semibold text-slate-100">Prompt: {c.prompt} · changed: {String(c.output_changed)} · max logit Δ: {c.max_logit_delta}</p>
                    <p className="text-slate-400"><strong>Base:</strong> {c.base_completion}</p>
                    <p className="text-emerald-300"><strong>Tuned:</strong> {c.tuned_completion}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {section === "evaluation" && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5">
            <pre className="text-xs text-slate-300 overflow-x-auto">{JSON.stringify(evaluation?.phase5_comparison ?? {}, null, 2)}</pre>
          </div>
        )}

        {section === "quantization" && (
          <div className="space-y-4">
            <div className="overflow-x-auto rounded-xl border border-slate-800">
              <table className="w-full text-sm text-left">
                <thead className="bg-slate-900 text-xs text-slate-400">
                  <tr>
                    <th className="p-3">Config</th>
                    <th className="p-3">Status</th>
                    <th className="p-3">State Dict</th>
                    <th className="p-3">Latency (s)</th>
                    <th className="p-3">tok/s</th>
                  </tr>
                </thead>
                <tbody>
                  {(evaluation?.phase6_quantization?.benchmarks ?? []).map((b) => (
                    <tr key={b.label} className="border-t border-slate-800">
                      <td className="p-3 font-medium">{b.label}</td>
                      <td className="p-3">{b.available ? "OK" : `Unavailable: ${b.error ?? ""}`}</td>
                      <td className="p-3">{formatBytes(b.state_dict_bytes)}</td>
                      <td className="p-3">{b.latency_s ?? "n/a"}</td>
                      <td className="p-3">{b.tokens_per_s ?? "n/a"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="space-y-2">
              <h3 className="text-sm font-semibold">Unavailable / Optional Techniques</h3>
              {(evaluation?.phase6_quantization?.unavailable_techniques ?? system?.unavailable_techniques ?? []).map((u) => (
                <div key={u.technique} className="rounded-lg border border-slate-800 bg-slate-900/40 p-3 text-xs">
                  <strong>{u.technique}</strong> ({u.status}): <span className="text-slate-400">{u.reason}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {section === "playground" && (
          <div className="space-y-4 max-w-3xl">
            <p className="text-xs text-slate-400">
              Active model: <strong className="text-sky-300">{models?.loaded_model ?? "None — load one in Models & Registry"}</strong>
            </p>
            <textarea
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              rows={3}
              className="w-full rounded-lg bg-slate-900 border border-slate-700 p-3 text-sm"
            />
            <div className="flex flex-wrap gap-4 items-center text-xs">
              <label className="flex items-center gap-2">
                Max new tokens:
                <input type="number" min={1} max={128} value={maxNewTokens} onChange={(e) => setMaxNewTokens(Number(e.target.value))} className="w-20 rounded bg-slate-900 border border-slate-700 px-2 py-1" />
              </label>
              <label className="flex items-center gap-2">
                Temperature:
                <input type="number" min={0} max={2} step={0.1} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} className="w-20 rounded bg-slate-900 border border-slate-700 px-2 py-1" />
              </label>
              <button disabled={busy} onClick={() => void handleGenerate()} className="px-4 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 font-medium text-sm">
                {busy ? "Generating..." : "Generate"}
              </button>
            </div>
            {genResult && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-2">
                <div className="flex gap-4 text-xs text-sky-300">
                  <span>{genResult.generated_tokens} tokens</span>
                  <span>{genResult.elapsed_s}s</span>
                  <span>{genResult.tokens_per_s} tok/s</span>
                  <span>device: {genResult.device}</span>
                </div>
                <pre className="whitespace-pre-wrap text-sm text-slate-100">{genResult.full_text}</pre>
              </div>
            )}
          </div>
        )}

        {section === "system" && system && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 text-sm space-y-1.5">
            <p><strong>Platform:</strong> {system.platform}</p>
            <p><strong>Python:</strong> {system.python_version}</p>
            <p><strong>PyTorch:</strong> {system.torch_version} (CUDA: {String(system.cuda_available)})</p>
            <p><strong>CPU / Torch Threads:</strong> {system.cpu_count} / {system.torch_num_threads}</p>
            <p><strong>Available RAM:</strong> {formatBytes(system.available_ram_bytes)}</p>
            <p><strong>Process RSS:</strong> {formatBytes(system.process_rss_bytes)}</p>
            <p><strong>Free Disk:</strong> {formatBytes(system.free_disk_bytes)}</p>
            <p><strong>Project Root:</strong> <code>{system.project_root}</code></p>
          </div>
        )}
      </main>
    </div>
  );
}
