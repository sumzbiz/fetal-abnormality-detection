import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Download,
  ExternalLink,
  FileImage,
  FileText,
  HelpCircle,
  Info,
  Layers,
  Lock,
  RefreshCcw,
  SplitSquareHorizontal,
  ThumbsDown,
  ThumbsUp,
  Upload,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type DragEvent } from "react";

import {
  api,
  ApiError,
  formatBytes,
  pct,
  type Decision,
  type Health,
  type Prediction,
  type Sample,
} from "../api";
import { useToast } from "../components/Toast";

type Phase = "idle" | "ready" | "working" | "done" | "error";
type View = "scan" | "heatmap" | "split";

const ACCEPT = ".jpg,.jpeg,.png,.dcm,.dicom,.bmp,.tif,.tiff,.webp,image/*,application/dicom";

const STEPS: { key: string; label: string }[] = [
  { key: "decode", label: "Read the image" },
  { key: "preprocess", label: "Find and clean the scan area" },
  { key: "plane_check", label: "Check it is a fetal brain plane" },
  { key: "classify", label: "Classify and calibrate" },
  { key: "explain", label: "Build the heatmap" },
  { key: "refer", label: "Apply the referral rule" },
];

// Soft hyphens so long medical words break cleanly in the small sample tiles.
const BREAKS: [RegExp, string][] = [
  [/(ventriculo)(megaly)/gi, "$1\u00ad$2"],
  [/(\w)(encephal)/gi, "$1\u00ad$2"],
  [/(colpo)(cephaly)/gi, "$1\u00ad$2"],
  [/(encephalo)(cele)/gi, "$1\u00ad$2"],
  [/(mal)(formation)/gi, "$1\u00ad$2"],
  [/(hypo)(plasia)/gi, "$1\u00ad$2"],
  [/(haem)(orrhage)/gi, "$1\u00ad$2"],
];

function breakable(label: string): string {
  return BREAKS.reduce((text, [re, rep]) => text.replace(re, rep), label);
}

function browserCanShow(file: File): boolean {
  const name = file.name.toLowerCase();
  if (name.endsWith(".dcm") || name.endsWith(".dicom") || name.endsWith(".tif") || name.endsWith(".tiff")) return false;
  return file.type.startsWith("image/") || /\.(jpe?g|png|bmp|webp)$/.test(name);
}

export default function AnalysePage({ health }: { health: Health | null }) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<View>("heatmap");
  const [opacity, setOpacity] = useState(0.7);
  const [split, setSplit] = useState(50);
  const [samples, setSamples] = useState<Sample[]>([]);

  useEffect(() => {
    api.samples().then((r) => setSamples(r.samples)).catch(() => setSamples([]));
  }, []);

  useEffect(() => {
    if (!file || !browserCanShow(file)) {
      setPreview(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const choose = useCallback((f: File) => {
    setFile(f);
    setResult(null);
    setError(null);
    setPhase("ready");
  }, []);

  const analyse = useCallback(
    async (f: File | null = file) => {
      if (!f) return;
      setPhase("working");
      setError(null);
      setResult(null);
      try {
        const r = await api.predict(f);
        setResult(r);
        setView(r.accepted ? "heatmap" : "scan");
        setPhase("done");
      } catch (e) {
        setError(e instanceof ApiError ? e.message : "Something went wrong while analysing the image.");
        setPhase("error");
      }
    },
    [file],
  );

  // Paste an image from the clipboard (for example a screenshot of the ultrasound screen).
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const f = Array.from(e.clipboardData?.files ?? []).find((x) => x.type.startsWith("image/"));
      if (f) choose(new File([f], f.name || "pasted-image.png", { type: f.type }));
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [choose]);

  const trySample = async (s: Sample) => {
    try {
      const f = await api.sampleFile(s);
      choose(f);
      analyse(f);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load the sample.");
      setPhase("error");
    }
  };

  return (
    <div className="workspace">
      <UploadPanel
        file={file}
        preview={preview}
        phase={phase}
        result={result}
        samples={samples}
        maxMb={health?.max_upload_mb ?? 20}
        onChoose={choose}
        onAnalyse={() => analyse()}
        onSample={trySample}
      />
      <ViewerPanel
        phase={phase}
        preview={preview}
        result={result}
        view={view}
        setView={setView}
        opacity={opacity}
        setOpacity={setOpacity}
        split={split}
        setSplit={setSplit}
        modelName={health?.arch_display_name}
      />
      <ResultPanel phase={phase} result={result} error={error} health={health} />
    </div>
  );
}

/* ---------------------------------------------------------------- Upload column */

function UploadPanel(props: {
  file: File | null;
  preview: string | null;
  phase: Phase;
  result: Prediction | null;
  samples: Sample[];
  maxMb: number;
  onChoose: (f: File) => void;
  onAnalyse: () => void;
  onSample: (s: Sample) => void;
}) {
  const { file, preview, phase, result, samples, maxMb, onChoose, onAnalyse, onSample } = props;
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) onChoose(f);
  };

  return (
    <section className="panel" aria-labelledby="upload-title">
      <div className="panel-head">
        <span className={`step ${file ? "done" : ""}`} aria-hidden="true">
          {file ? <Check size={14} /> : 1}
        </span>
        <h2 id="upload-title">Upload a scan</h2>
      </div>

      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        className="visually-hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) onChoose(f);
          e.target.value = "";
        }}
      />

      {!file ? (
        <div
          className={`dropzone ${dragging ? "dragging" : ""}`}
          role="button"
          tabIndex={0}
          onClick={() => input.current?.click()}
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
        >
          <span className="dropzone-icon">
            <Upload size={22} aria-hidden="true" />
          </span>
          <strong>Drop an ultrasound image here</strong>
          <span className="small">or click to choose a file, or paste a screenshot</span>
          <span className="hint">JPEG, PNG or DICOM, up to {maxMb} MB. One axial brain view.</span>
        </div>
      ) : (
        <div
          className="file-card"
          onDragOver={(e) => e.preventDefault()}
          onDrop={onDrop}
          title="Drop another image to replace this one"
        >
          {preview ? (
            <img src={preview} alt="" />
          ) : (
            <span className="thumb-fallback">
              <FileImage size={22} aria-hidden="true" />
            </span>
          )}
          <div style={{ minWidth: 0 }}>
            <div className="file-name" title={file.name}>
              {file.name}
            </div>
            <div className="file-meta">
              {formatBytes(file.size)}
              {result?.file.format ? `, ${result.file.format.toUpperCase()}` : ""}
            </div>
            <button className="btn btn-quiet" onClick={() => input.current?.click()}>
              <RefreshCcw size={14} aria-hidden="true" />
              Choose another
            </button>
          </div>
        </div>
      )}

      <div className="upload-actions">
        <button
          className="btn btn-primary btn-block"
          disabled={!file || phase === "working"}
          onClick={onAnalyse}
        >
          {phase === "working" ? "Analysing…" : phase === "done" ? "Analyse again" : "Analyse scan"}
        </button>
      </div>

      {samples.length > 0 && (
        <div className="samples">
          <p>No scan at hand? Try a sample from the test set:</p>
          <div className="sample-grid">
            {samples.slice(0, 8).map((s) => (
              <button
                key={s.file}
                className="sample"
                onClick={() => onSample(s)}
                disabled={phase === "working"}
                title={s.note ? `${s.label}: ${s.note}` : s.label}
              >
                <img src={`/api/samples/${encodeURIComponent(s.file)}`} alt="" loading="lazy" />
                <span className="sample-label">{breakable(s.label)}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      <PipelineTrace phase={phase} result={result} />
    </section>
  );
}

function PipelineTrace({ phase, result }: { phase: Phase; result: Prediction | null }) {
  const t = result?.timings_ms ?? {};
  const rejectedAt = result && !result.accepted ? (t.plane_check !== undefined ? "plane_check" : "decode") : null;
  const total = Object.values(t).reduce((a, b) => a + b, 0);
  return (
    <div className="trace" aria-live="polite">
      <h3>What happens to the scan</h3>
      <ol>
        {STEPS.map((s, i) => {
          let state = "";
          let ms: string | null = null;
          if (result) {
            const rejIndex = rejectedAt ? STEPS.findIndex((x) => x.key === rejectedAt) : -1;
            if (rejectedAt && i > rejIndex) state = "skipped";
            else if (rejectedAt && i === rejIndex) state = "failed";
            else state = "done";
            if (s.key in t) ms = `${Math.round(t[s.key])} ms`;
            else if (state === "done") ms = "<1 ms";
          }
          return (
            <li key={s.key} className={state}>
              <span className="trace-mark" aria-hidden="true">
                {state === "done" && <Check size={11} strokeWidth={3} />}
                {state === "failed" && <XCircle size={12} />}
              </span>
              <span>{s.label}</span>
              <span className="trace-ms num">{ms ?? (phase === "working" ? "…" : "")}</span>
            </li>
          );
        })}
      </ol>
      {result && (
        <div className="trace-total">
          <span>Total on this computer</span>
          <span className="num">{(total / 1000).toFixed(2)} s</span>
        </div>
      )}
    </div>
  );
}

/* ---------------------------------------------------------------- Scan viewer (the monitor) */

function ViewerPanel(props: {
  phase: Phase;
  preview: string | null;
  result: Prediction | null;
  view: View;
  setView: (v: View) => void;
  opacity: number;
  setOpacity: (v: number) => void;
  split: number;
  setSplit: (v: number) => void;
  modelName?: string;
}) {
  const { phase, preview, result, view, setView, opacity, setOpacity, split, setSplit, modelName } = props;
  const hasHeat = Boolean(result?.accepted && result.images.heatmap);
  const scan = result?.images.scan ?? null;
  const showHeat = hasHeat && view !== "scan";
  const plane = result?.plane_check.brain_probability;

  return (
    <section className="panel" aria-labelledby="viewer-title">
      <div className="panel-head">
        <span className={`step ${result ? "done" : ""}`} aria-hidden="true">
          {result ? <Check size={14} /> : 2}
        </span>
        <h2 id="viewer-title">Scan and explanation</h2>
        <span className="spacer" />
      </div>
      <div className="viewer-tools">
        <div className="segmented" role="group" aria-label="View">
          <button aria-pressed={view === "scan"} onClick={() => setView("scan")} disabled={!scan}>
            <FileImage size={14} aria-hidden="true" /> Scan
          </button>
          <button aria-pressed={view === "heatmap"} onClick={() => setView("heatmap")} disabled={!hasHeat}>
            <Layers size={14} aria-hidden="true" /> Heatmap
          </button>
          <button aria-pressed={view === "split"} onClick={() => setView("split")} disabled={!hasHeat}>
            <SplitSquareHorizontal size={14} aria-hidden="true" /> Compare
          </button>
        </div>
        <label className="opacity">
          <span>Heatmap</span>
          <input
            type="range"
            min={0}
            max={100}
            value={Math.round(opacity * 100)}
            disabled={!showHeat}
            onChange={(e) => setOpacity(Number(e.target.value) / 100)}
            style={{ "--fill": `${opacity * 100}%` } as CSSProperties}
            aria-label="Heatmap opacity"
          />
          <span className="num">{Math.round(opacity * 100)}%</span>
        </label>
      </div>

      <div className="monitor">
        <div className="readouts">
          <span>
            Plane check{" "}
            <strong>
              {result
                ? result.accepted
                  ? `passed (${pct(plane, 1)})`
                  : plane === null
                    ? "not run"
                    : "not a brain plane"
                : phase === "working"
                  ? "running"
                  : "waiting"}
            </strong>
          </span>
          <span>
            Model <strong>{result?.model.display_name ?? modelName ?? "…"}</strong>
          </span>
        </div>

        <div className="monitor-body">
        <span className="greyscale" aria-hidden="true" />
        <div className="screen screen-corners">
          {phase === "working" && (
            <>
              {preview && <img className="layer scan-dim" src={preview} alt="Uploaded scan being analysed" />}
              {!preview && <EmptyFan />}
              <div className="sweep" aria-hidden="true" />
              <div className="working-label">Analysing on this computer…</div>
            </>
          )}
          {phase !== "working" && scan && (
            <>
              <img className="layer" src={scan} alt="Scan area used by the model, after cropping and clean-up" />
              {showHeat && view === "heatmap" && (
                <img
                  className="layer heat reveal"
                  src={result!.images.heatmap!}
                  alt={`Heatmap of the regions that most influenced the suggestion ${result!.suggestion?.display_name}`}
                  style={{ opacity }}
                />
              )}
              {showHeat && view === "split" && (
                <>
                  <img
                    className="layer heat"
                    src={result!.images.heatmap!}
                    alt=""
                    style={{ opacity, clipPath: `inset(0 ${100 - split}% 0 0)` }}
                  />
                  <div className="split-handle" style={{ left: `${split}%` }} aria-hidden="true" />
                  <div className="split-tags" aria-hidden="true">
                    <span>Heatmap</span>
                    <span>Scan</span>
                  </div>
                  <input
                    className="split-range"
                    type="range"
                    min={0}
                    max={100}
                    value={split}
                    onChange={(e) => setSplit(Number(e.target.value))}
                    aria-label="Compare: move the divider between heatmap and scan"
                  />
                </>
              )}
            </>
          )}
          {phase !== "working" && !scan && (
            <div className="empty-screen">
              <div>
                <EmptyFan />
                <p>
                  <strong>Your scan appears here</strong>
                  The model checks that the image is an axial brain view, cleans the scan area and
                  suggests one of 16 classes, with a heatmap of where it looked.
                </p>
              </div>
            </div>
          )}
        </div>
        <span className="depth" aria-hidden="true">
          {Array.from({ length: 21 }, (_, i) => (
            <i key={i} className={i % 5 === 0 ? "major" : ""} style={{ top: `calc(${i * 5}% - ${i === 20 ? 1 : 0}px)` }} />
          ))}
        </span>
        </div>

        <div className="readouts bottom">
          <span>
            {showHeat ? (
              <>
                Heatmap for <strong>{result?.suggestion?.display_name}</strong>
              </>
            ) : scan ? (
              "Scan area, cropped and cleaned"
            ) : (
              "Axial view: trans-thalamic, trans-ventricular or trans-cerebellar"
            )}
          </span>
          {showHeat && (
            <span className="legend" aria-label="Heatmap colour scale: blue is less influence, red is more">
              <span>less</span>
              <span className="legend-bar" />
              <span>more influence</span>
            </span>
          )}
        </div>
      </div>
    </section>
  );
}

function EmptyFan() {
  return (
    <svg className="fan" viewBox="0 0 200 150" aria-hidden="true">
      <path d="M100 8 L180 118 A112 112 0 0 1 20 118 Z" fill="none" stroke="#2b4266" strokeWidth="1.5" />
      <path d="M100 8 L160 90 A80 80 0 0 1 40 90 Z" fill="none" stroke="#1d3150" strokeWidth="1" />
      <ellipse cx="100" cy="86" rx="34" ry="27" fill="none" stroke="#4aa3ff" strokeOpacity="0.55" strokeWidth="1.6" />
      <path d="M100 60 V112" stroke="#4aa3ff" strokeOpacity="0.35" strokeWidth="1.2" />
      <path d="M86 80 q6 -6 12 0 M102 80 q6 -6 12 0" fill="none" stroke="#4aa3ff" strokeOpacity="0.3" strokeWidth="1.2" />
    </svg>
  );
}

/* ---------------------------------------------------------------- Result column */

function ResultPanel({
  phase,
  result,
  error,
  health,
}: {
  phase: Phase;
  result: Prediction | null;
  error: string | null;
  health: Health | null;
}) {
  const threshold = result?.model.referral_threshold ?? health?.referral_threshold;
  return (
    <section className="panel result-panel" aria-labelledby="result-title" aria-live="polite">
      <div className="panel-head">
        <span className={`step ${result ? "done" : ""}`} aria-hidden="true">
          {result ? <Check size={14} /> : 3}
        </span>
        <h2 id="result-title">Result</h2>
      </div>

      {phase === "error" && error && (
        <div className="banner error" role="alert">
          <AlertTriangle size={20} aria-hidden="true" />
          <div>
            <h3>The image could not be analysed</h3>
            <p>{error}</p>
          </div>
        </div>
      )}

      {!result && phase !== "error" && (
        <div className="result-idle">
          <p>
            {phase === "working"
              ? "The model is working. This usually takes under a second."
              : "The suggestion, its confidence, the referral advice and a PDF report appear here after you analyse a scan."}
          </p>
          <ul className="facts">
            <li>
              <span className="icon">
                <Lock size={15} aria-hidden="true" />
              </span>
              <span>
                <strong>Stays on this computer</strong>
                The scan is analysed here and never sent over the internet.
              </span>
            </li>
            <li>
              <span className="icon">
                <Layers size={15} aria-hidden="true" />
              </span>
              <span>
                <strong>Shows its evidence</strong>
                A heatmap marks the parts of the scan that drove the suggestion.
              </span>
            </li>
            <li>
              <span className="icon">
                <FileText size={15} aria-hidden="true" />
              </span>
              <span>
                <strong>Ready for the notes</strong>
                A PDF report with the images, the result and space for your signature.
              </span>
            </li>
          </ul>
          <div className="rule-card">
            <strong>Referral rule.</strong> The app advises referral to a fetal medicine specialist when
            the model's top class is not normal, or when it suggests normal with a calibrated confidence
            below {threshold !== undefined ? pct(threshold) : "the threshold"}. The threshold is set on
            validation data to favour catching abnormal scans and is never below 50%: under that, some
            anomaly is more likely than normal.
          </div>
        </div>
      )}

      {result && !result.accepted && (
        <>
          <div className="banner hold">
            <Info size={20} aria-hidden="true" />
            <div>
              <h3>Not classified</h3>
              <p>{result.rejection_reason}</p>
              {result.plane_check.brain_probability !== null && (
                <p className="rule-line num">
                  Plane check: {pct(result.plane_check.brain_probability, 1)} brain-plane likelihood, needs{" "}
                  {pct(result.plane_check.threshold, 1)}.
                </p>
              )}
            </div>
          </div>
          <ReportActions id={result.id} />
        </>
      )}

      {result && result.accepted && result.suggestion && (
        <>
          <div className="suggests">
            <div>
              <div className="suggests-label">Model suggests</div>
              <div className="suggests-class">{result.suggestion.display_name}</div>
            </div>
            <ConfidenceRing value={result.suggestion.probability} />
          </div>

          <div className="section-label">Top three</div>
          <ol className="top3">
            {result.top3.map((s) => (
              <li key={s.folder}>
                <span>{s.display_name}</span>
                <span className="num">{pct(s.probability, 1)}</span>
                <span className="bar" aria-hidden="true">
                  <i style={{ width: `${Math.max(1, s.probability * 100)}%` }} />
                </span>
              </li>
            ))}
          </ol>

          {result.referral && (
            <div className={`banner ${result.referral.refer ? "refer" : "clear"}`}>
              {result.referral.refer ? (
                <AlertTriangle size={20} aria-hidden="true" />
              ) : (
                <CheckCircle2 size={20} aria-hidden="true" />
              )}
              <div>
                <h3>{result.referral.headline}</h3>
                <p>{result.referral.reason}</p>
              </div>
            </div>
          )}

          <ReportActions id={result.id} />
          <Assessment key={result.id} id={result.id} />
        </>
      )}
    </section>
  );
}

function ConfidenceRing({ value }: { value: number }) {
  const r = 32;
  const c = 2 * Math.PI * r;
  const label = useMemo(() => pct(value), [value]);
  return (
    <div className="ring" role="img" aria-label={`Calibrated confidence ${label}`}>
      <svg width="76" height="76" viewBox="0 0 76 76">
        <circle cx="38" cy="38" r={r} fill="none" stroke="var(--track)" strokeWidth="7" />
        <circle
          cx="38"
          cy="38"
          r={r}
          fill="none"
          stroke="var(--series)"
          strokeWidth="7"
          strokeLinecap="round"
          strokeDasharray={`${c * value} ${c}`}
        />
      </svg>
      <div className="ring-value">
        <div>
          <strong className="num">{label}</strong>
          <span>confidence</span>
        </div>
      </div>
    </div>
  );
}

function ReportActions({ id }: { id: string }) {
  return (
    <div className="report-actions">
      <a className="btn btn-primary" href={api.reportUrl(id, true)} download>
        <Download size={16} aria-hidden="true" />
        Download report (PDF)
      </a>
      <a className="btn btn-secondary" href={api.reportUrl(id)} target="_blank" rel="noreferrer" title="Open the report in a new tab">
        <ExternalLink size={16} aria-hidden="true" />
        Open
      </a>
    </div>
  );
}

function Assessment({ id }: { id: string }) {
  const toast = useToast();
  const [decision, setDecision] = useState<Decision | null>(null);
  const [name, setName] = useState("");
  const [notes, setNotes] = useState("");
  const [saving, setSaving] = useState(false);
  const [savedAt, setSavedAt] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const save = async () => {
    if (!decision) return;
    setSaving(true);
    setErr(null);
    try {
      await api.decide(id, decision, name, notes);
      setSavedAt(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
      toast("Assessment saved to the audit log");
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Could not save the assessment.");
    } finally {
      setSaving(false);
    }
  };

  const options: { key: Decision; label: string; icon: typeof ThumbsUp }[] = [
    { key: "agree", label: "Agree", icon: ThumbsUp },
    { key: "disagree", label: "Disagree", icon: ThumbsDown },
    { key: "uncertain", label: "Unsure", icon: HelpCircle },
  ];
  return (
    <div className="assess">
      <h3>Your assessment</h3>
      <div className="segmented" role="group" aria-label="Do you agree with the suggestion?">
        {options.map(({ key, label, icon: Icon }) => (
          <button key={key} aria-pressed={decision === key} onClick={() => setDecision(key)}>
            <Icon size={14} aria-hidden="true" /> {label}
          </button>
        ))}
      </div>
      {decision && (
        <div className="two">
          <label className="field">
            Clinician name (optional)
            <input value={name} onChange={(e) => setName(e.target.value)} maxLength={120} autoComplete="name" />
          </label>
          <label className="field">
            Notes (optional)
            <textarea rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} maxLength={2000} />
          </label>
          <button className="btn btn-secondary" onClick={save} disabled={saving}>
            {saving ? "Saving…" : "Save assessment"}
          </button>
          {savedAt && (
            <span className="saved-note">
              <CheckCircle2 size={15} aria-hidden="true" /> Saved at {savedAt}; it appears in the report and history.
            </span>
          )}
          {err && <span className="small" style={{ color: "var(--danger)" }}>{err}</span>}
        </div>
      )}
    </div>
  );
}
