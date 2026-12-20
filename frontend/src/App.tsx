import { useEffect, useState } from "react";
import {
  Activity, ArrowRight, BarChart3, BookOpen, Cpu, Database, FlaskConical,
  Gauge, Hash, Layers, LayoutDashboard, MessageSquare, Sliders, Sparkles,
} from "lucide-react";
import { api, type ExperimentRun, type GenerateResult, type ModelsResponse, type SystemInfo } from "./api";

const sections = [
  { id: "overview", label: "Project Overview", icon: LayoutDashboard },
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
type Section = typeof sections[number]["id"];

function bytes(value: number | null | undefined) {
  if (value == null) return "n/a";
  if (value < 1024) return value + " B";
  if (value < 1024 ** 2) return (value / 1024).toFixed(1) + " KiB";
  if (value < 1024 ** 3) return (value / 1024 ** 2).toFixed(1) + " MiB";
  return (value / 1024 ** 3).toFixed(2) + " GiB";
}

function LossChart({ run }: { run: ExperimentRun }) {
  const points = run.loss_curve.map(p => ({ x: p.step, y: p.val_loss ?? p.train_loss ?? p.loss }))
    .filter((p): p is { x: number; y: number } => p.y != null);
  if (points.length < 2) return <p className="muted">Insufficient loss points recorded.</p>;
  const minX = Math.min(...points.map(p => p.x)), maxX = Math.max(...points.map(p => p.x));
  const minY = Math.min(...points.map(p => p.y)), maxY = Math.max(...points.map(p => p.y));
  const x = (v: number) => 42 + (v - minX) / Math.max(1, maxX - minX) * 510;
  const y = (v: number) => 132 - (v - minY) / Math.max(0.000001, maxY - minY) * 102;
  return <svg className="loss-chart" viewBox="0 0 580 165" role="img" aria-label="Recorded training loss over steps">
    {[30, 64, 98, 132].map(v => <line key={v} x1="42" x2="552" y1={v} y2={v} className="chart-grid" />)}
    <polyline points={points.map(p => x(p.x) + "," + y(p.y)).join(" ")} fill="none" className="chart-line" />
    {points.map(p => <circle key={p.x} cx={x(p.x)} cy={y(p.y)} r="3" className="chart-dot" />)}
    <text x="42" y="18">Max {maxY.toFixed(3)}</text>
    <text x="42" y="154">Min {minY.toFixed(3)} · Steps {minX}–{maxX}</text>
  </svg>;
}

export default function App() {
  const [section, setSection] = useState<Section>("overview");
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [datasets, setDatasets] = useState<Awaited<ReturnType<typeof api.datasets>>>([]);
  const [tokenizers, setTokenizers] = useState<Awaited<ReturnType<typeof api.tokenizers>>>([]);
  const [experiments, setExperiments] = useState<Awaited<ReturnType<typeof api.experiments>> | null>(null);
  const [evaluation, setEvaluation] = useState<Awaited<ReturnType<typeof api.evaluation>> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [prompt, setPrompt] = useState("To be, or not to be:");
  const [maxNewTokens, setMaxNewTokens] = useState(20);
  const [temperature, setTemperature] = useState(0);
  const [result, setResult] = useState<GenerateResult | null>(null);

  async function refresh() {
    try {
      setError(null);
      const [sys, mod, ds, tok, exp, ev] = await Promise.all([
        api.system(), api.models(), api.datasets(), api.tokenizers(), api.experiments(), api.evaluation(),
      ]);
      setSystem(sys); setModels(mod); setDatasets(ds); setTokenizers(tok); setExperiments(exp); setEvaluation(ev);
    } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
  }
  useEffect(() => { void refresh(); }, []);

  async function load(id: string, source: "hf" | "gpt_checkpoint", adapter?: string, openDemo = false) {
    setBusy(true); setError(null); setResult(null);
    try {
      await api.loadModel({ model_id: id, source, adapter_path: adapter });
      await refresh();
      if (openDemo) setSection("playground");
    } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
    finally { setBusy(false); }
  }
  async function unload() {
    setBusy(true);
    try { await api.unloadModel(); setResult(null); await refresh(); }
    catch (err) { setError(err instanceof Error ? err.message : String(err)); }
    finally { setBusy(false); }
  }
  async function generate() {
    setBusy(true); setError(null); setResult(null);
    try { setResult(await api.generate({ prompt, max_new_tokens: maxNewTokens, temperature, top_k: 40, seed: 42 })); }
    catch (err) { setError(err instanceof Error ? err.message : String(err)); }
    finally { setBusy(false); }
  }

  const pipeline: { title: string; description: string; page: Section; icon: typeof Database }[] = [
    { title: "Prepare data", description: "Clean text and split it into training and validation sets.", page: "datasets", icon: Database },
    { title: "Tokenize", description: "Turn text into token IDs with a byte-level BPE tokenizer.", page: "tokenizers", icon: Hash },
    { title: "Train a model", description: "Build and train a small GPT-style transformer from scratch.", page: "experiments", icon: Layers },
    { title: "Evaluate & serve", description: "Compare recorded results and generate text locally.", page: "playground", icon: MessageSquare },
  ];

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><BookOpen size={22} /></div>
        <div><strong>LLM Foundry</strong><span>Local AI workspace</span></div></div>
      <div className="nav-caption">Workspace</div>
      <nav aria-label="Workspace navigation">
        {sections.map(({ id, label, icon: Icon }) => <button key={id} className={section === id ? "nav-item selected" : "nav-item"}
          aria-current={section === id ? "page" : undefined} onClick={() => setSection(id)}>
          <Icon size={17} strokeWidth={1.8} /><span>{label}</span>
        </button>)}
      </nav>
      <div className="sidebar-note"><span className="status-dot" />{system ? "Backend connected" : "Connecting to backend"}</div>
    </aside>
    <main className="main-content">
      <header className="page-header"><div><div className="eyebrow">LLM Foundry / Workspace</div>
        <h1>{sections.find(s => s.id === section)?.label}</h1></div>
        <button className="button secondary" onClick={() => void refresh()}>Refresh data</button>
      </header>
      {error && <div className="notice error" role="alert">{error}</div>}
      {section === "overview" && <div className="page-stack">
        <section className="hero">
          <div className="hero-copy"><div className="eyebrow">Project introduction</div>
            <h2>From raw text to a working language model.</h2>
            <p>LLM Foundry is a local-first platform for building, training, evaluating and running language models. Explore the work behind the models, then try generating text yourself.</p>
            <div className="actions">
              <button className="button primary" onClick={() => setSection("playground")}>Open live demo <ArrowRight size={16} /></button>
              <button className="button secondary" onClick={() => setSection("experiments")}>View training results</button>
            </div>
          </div>
          <div className="hero-art" aria-hidden="true"><div className="art-ring ring-one" /><div className="art-ring ring-two" /><div className="art-ring ring-three" /><div className="art-center"><Layers size={35} /></div></div>
        </section>
        <section><div className="section-heading"><div className="eyebrow">How it works</div><h2>The model lifecycle</h2></div>
          <div className="pipeline">{pipeline.map(({ title, description, page, icon: Icon }, i) => <button className="step-card" key={title} onClick={() => setSection(page)}>
            <div className="step-top"><span className="step-icon"><Icon size={20} /></span><span className="step-number">0{i + 1}</span></div>
            <h3>{title}</h3><p>{description}</p><span className="step-link">Explore <ArrowRight size={14} /></span>
          </button>)}</div>
        </section>
        <section><div className="section-heading"><div className="eyebrow">Local workspace</div><h2>Project at a glance</h2></div>
          <div className="stats-grid">{[
            ["Datasets", datasets.length], ["Tracked runs", experiments?.count ?? 0],
            ["GPT checkpoints", models?.gpt_checkpoints.length ?? 0], ["LoRA adapters", models?.lora_adapters.length ?? 0],
          ].map(([label, value]) => <div className="stat-card" key={label}><span>{label}</span><strong>{value}</strong></div>)}</div>
        </section>
        <section className="demo-callout"><div><div className="eyebrow">Recruiter walkthrough</div><h2>See text generation in action</h2>
          <p>Open the Inference Playground, load the cached SmolLM2 model and generate a completion. The result includes elapsed time and tokens per second.</p></div>
          <button className="button primary" onClick={() => setSection("playground")}>Go to playground <ArrowRight size={16} /></button>
        </section>
      </div>}
      {section === "datasets" && <div className="page-stack"><p className="intro">Processed text collections available for training and validation.</p>
        {datasets.map(d => <article className="panel" key={d.name}><h2>{d.name}</h2><p className="muted">{bytes(d.size_bytes)}</p><p className="path">{d.path}</p></article>)}</div>}
      {section === "tokenizers" && <div className="page-stack"><p className="intro">Tokenizers convert text into numerical IDs that a model can process.</p>
        {tokenizers.map(t => <article className="panel" key={t.name}><h2>{t.name}</h2><p className="muted">Vocabulary size · {t.vocab_size ?? "n/a"}</p><p className="path">{t.path}</p></article>)}</div>}
      {section === "architecture" && <div className="page-stack"><p className="intro">The project includes a small GPT decoder built from scratch and a separate pretrained model baseline.</p>
        <article className="panel"><h2>From-scratch GPT</h2><p>Pre-LayerNorm decoder with learned positional embeddings, causal attention and a tied language-model head.</p>
          <p className="muted">Verified configurations · nano-2m (2,001,216 parameters) and tiny-5m (5,034,240 parameters).</p></article>
        <article className="panel"><h2>Pretrained baseline</h2><p>HuggingFaceTB/SmolLM2-360M · 361,821,120 parameters. Used for local inference and LoRA experiments.</p></article></div>}
      {(section === "training" || section === "experiments") && <div className="page-stack">
        <p className="intro">Recorded training runs and their measured loss curves. Lower validation loss indicates better next-token predictions on the validation data.</p>
        {(experiments?.runs ?? []).map(run => <article className="panel" key={run.run_id}><h2>{run.name}</h2>
          <p className="muted">{run.model_type} · {run.device} · {run.duration_s.toFixed(2)}s {run.mlflow_run_id && "· MLflow tracked"}</p>
          <LossChart run={run} /><div className="metrics">{Object.entries(run.metrics).map(([key, value]) => <span key={key}>{key} <b>{typeof value === "number" ? value.toFixed(4) : String(value)}</b></span>)}</div>
          {run.subjective_notes?.summary && <p className="note">{run.subjective_notes.summary}</p>}</article>)}</div>}
      {section === "models" && <div className="page-stack"><p className="intro">Load a local checkpoint or cached pretrained model for text generation.</p>
        <div className="notice">Loaded model · <b>{models?.loaded_model ?? "None"}</b> {models?.loaded_model && <button className="button secondary" disabled={busy} onClick={() => void unload()}>Unload</button>}</div>
        {(models?.gpt_checkpoints ?? []).map(c => <article className="panel row-panel" key={c.model_id}><div><h2>{c.model_id}</h2><p className="muted">From-scratch GPT · {bytes(c.size_bytes)}</p></div>
          <button className="button primary" disabled={busy} onClick={() => void load(c.model_id, "gpt_checkpoint")}>Load</button></article>)}
        {(models?.hf_cached_models ?? []).map(m => <article className="panel row-panel" key={m.repo_id}><div><h2>{m.repo_id}</h2><p className="muted">HF cache · {bytes(m.total_bytes)} · {m.has_weights ? "Weights ready" : "Tokenizer only"}</p></div>
          {m.has_weights && <button className="button primary" disabled={busy} onClick={() => void load(m.repo_id, "hf")}>Load</button>}</article>)}</div>}
      {section === "lora" && <div className="page-stack"><p className="intro">LoRA trains small adapter weights while keeping the base model frozen.</p>
        {(models?.lora_adapters ?? []).map(a => <article className="panel row-panel" key={a.name}><div><h2>{a.name}</h2>
          <p className="muted">Base · {a.base_model ?? "unknown"} · Trainable · {a.trainable_pct ?? "n/a"}% · {bytes(a.size_bytes)}</p></div>
          {a.base_model && <button className="button primary" disabled={busy} onClick={() => void load(a.base_model!, "hf", a.path)}>Load adapter</button>}</article>)}
        <h2>Base vs tuned output</h2>{evaluation?.lora_comparison?.comparisons.map(c => <article className="panel" key={c.prompt}>
          <h3>{c.prompt}</h3><p className="muted">Output changed · {String(c.output_changed)} · Max logit delta · {c.max_logit_delta}</p>
          <p><b>Base</b> · {c.base_completion}</p><p><b>Tuned</b> · {c.tuned_completion}</p></article>)}</div>}
      {section === "evaluation" && <div className="page-stack"><p className="intro">Recorded evaluation results and checkpoint comparisons.</p>
        <article className="panel"><pre className="data-output">{JSON.stringify(evaluation?.phase5_comparison ?? {}, null, 2)}</pre></article></div>}
      {section === "quantization" && <div className="page-stack"><p className="intro">Compare model size and inference speed at different numerical precisions on CPU.</p>
        <div className="panel table-wrap"><table><thead><tr><th>Config</th><th>Status</th><th>Size</th><th>Latency (s)</th><th>Tokens/s</th></tr></thead><tbody>
          {(evaluation?.phase6_quantization?.benchmarks ?? []).map(b => <tr key={b.label}><td>{b.label}</td><td>{b.available ? "OK" : b.error ?? "Unavailable"}</td>
            <td>{bytes(b.state_dict_bytes)}</td><td>{b.latency_s ?? "n/a"}</td><td>{b.tokens_per_s ?? "n/a"}</td></tr>)}</tbody></table></div>
        <h2>Optional techniques</h2>{(evaluation?.phase6_quantization?.unavailable_techniques ?? system?.unavailable_techniques ?? []).map(u =>
          <article className="panel" key={u.technique}><h3>{u.technique}</h3><p className="muted">{u.status} · {u.reason}</p></article>)}</div>}
      {section === "playground" && <div className="page-stack demo-page">
        <p className="intro">Generate a completion using a model loaded on this machine. A token is a piece of text processed by the model.</p>
        <article className="panel"><div className="eyebrow">Step 1</div><h2>Choose a model</h2>
          <p className="muted">Active model · <b>{models?.loaded_model ?? "None"}</b></p>
          <div className="actions">
            {models?.hf_cached_models.filter(m => m.has_weights).map(m => <button key={m.repo_id} className="button primary" disabled={busy}
              onClick={() => void load(m.repo_id, "hf")}>{busy ? "Working…" : "Load " + m.repo_id.split("/").pop()}</button>)}
            <button className="button secondary" onClick={() => setSection("models")}>Model registry</button>
          </div></article>
        <article className="panel"><div className="eyebrow">Step 2</div><h2>Write a prompt</h2>
          <label className="field-label" htmlFor="prompt">Text to continue</label>
          <textarea id="prompt" value={prompt} onChange={e => setPrompt(e.target.value)} rows={4} />
          <div className="fields"><label>Max new tokens<input type="number" min={1} max={128} value={maxNewTokens} onChange={e => setMaxNewTokens(Number(e.target.value))} /></label>
            <label>Temperature<input type="number" min={0} max={2} step={0.1} value={temperature} onChange={e => setTemperature(Number(e.target.value))} /></label></div>
          <button className="button primary" disabled={busy || !models?.loaded_model || !prompt.trim() || maxNewTokens < 1 || maxNewTokens > 128}
            onClick={() => void generate()}>{busy ? "Generating…" : "Generate text"} <ArrowRight size={16} /></button>
          {!models?.loaded_model && <p className="muted">Load a model above to enable generation.</p>}
        </article>
        {result && <article className="panel output-panel" aria-live="polite"><div className="eyebrow">Step 3</div><h2>Generated text</h2>
          <div className="metrics"><span>{result.generated_tokens} tokens</span><span>{result.elapsed_s}s</span><span>{result.tokens_per_s} tok/s</span><span>{result.device}</span></div>
          <pre className="generated-text">{result.full_text}</pre></article>}
      </div>}
      {section === "system" && system && <article className="panel"><h2>Runtime details</h2><div className="details-grid">
        {Object.entries({ Platform: system.platform, Python: system.python_version, PyTorch: system.torch_version,
          CUDA: String(system.cuda_available), "CPU cores": system.cpu_count, "Torch threads": system.torch_num_threads,
          "Available RAM": bytes(system.available_ram_bytes), "Process RSS": bytes(system.process_rss_bytes),
          "Free disk": bytes(system.free_disk_bytes), "Project root": system.project_root
        }).map(([key, value]) => <div key={key}><span>{key}</span><b>{value}</b></div>)}</div></article>}
    </main>
  </div>;
}

