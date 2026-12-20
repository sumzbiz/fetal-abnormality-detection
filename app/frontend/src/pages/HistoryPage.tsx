import { AlertTriangle, CheckCircle2, Download, Info, RefreshCcw, ScanLine } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import { api, pct, type HistoryItem, type HistoryResponse } from "../api";

type Filter = "all" | "referred" | "clear" | "rejected";

const DECISION_TEXT: Record<string, string> = {
  agree: "Agreed",
  disagree: "Disagreed",
  uncertain: "Unsure",
};

function when(iso: string): string {
  const d = new Date(iso);
  const today = new Date();
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  if (d.toDateString() === today.toDateString()) return `Today, ${time}`;
  return `${d.toLocaleDateString([], { day: "numeric", month: "short", year: "numeric" })}, ${time}`;
}

export default function HistoryPage({ onAnalyse }: { onAnalyse: () => void }) {
  const [data, setData] = useState<HistoryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<Filter>("all");

  const load = useCallback(async () => {
    try {
      setData(await api.history(500));
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load the history.");
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const items = useMemo(() => {
    const all = data?.items ?? [];
    if (filter === "referred") return all.filter((r) => r.accepted && r.referred);
    if (filter === "clear") return all.filter((r) => r.accepted && r.referred === false);
    if (filter === "rejected") return all.filter((r) => !r.accepted);
    return all;
  }, [data, filter]);

  const stats = data?.stats;
  const notClassified = stats ? stats.analyses - stats.accepted : 0;
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>History</h1>
          <p>
            Every analysis on this computer, newest first. The audit log keeps a fingerprint of each file
            (its SHA-256 hash), the suggestion and your assessment, never the image itself.
          </p>
        </div>
        <button className="btn btn-secondary" onClick={load}>
          <RefreshCcw size={16} aria-hidden="true" />
          Refresh
        </button>
      </div>

      {error && (
        <div className="banner error" role="alert">
          <AlertTriangle size={20} aria-hidden="true" />
          <div>
            <h3>History unavailable</h3>
            <p>{error}</p>
          </div>
        </div>
      )}

      {stats && (
        <div className="stat-row">
          <Stat label="Analyses" value={stats.analyses} />
          <Stat label="Referral advised" value={stats.referred} note={stats.accepted ? `${pct(stats.referred / stats.accepted)} of classified scans` : undefined} />
          <Stat label="Not classified" value={notClassified} note="Failed the brain-plane check" />
          <Stat label="Assessments recorded" value={stats.decided} />
        </div>
      )}

      {data && data.items.length > 0 && (
        <div className="chips" role="group" aria-label="Filter">
          {(
            [
              ["all", "All"],
              ["referred", "Referral advised"],
              ["clear", "No referral"],
              ["rejected", "Not classified"],
            ] as [Filter, string][]
          ).map(([key, label]) => (
            <button key={key} className="chip" aria-pressed={filter === key} onClick={() => setFilter(key)}>
              {label}
            </button>
          ))}
        </div>
      )}

      {data && data.items.length === 0 && (
        <div className="table-wrap">
          <div className="empty">
            <h2>No analyses yet</h2>
            <p>Analyse a scan and it is listed here, with its report and your assessment.</p>
            <button className="btn btn-primary" onClick={onAnalyse}>
              <ScanLine size={16} aria-hidden="true" />
              Analyse a scan
            </button>
          </div>
        </div>
      )}

      {items.length > 0 && (
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th>Time</th>
                <th>File</th>
                <th>Model suggestion</th>
                <th className="num">Confidence</th>
                <th>Referral</th>
                <th>Assessment</th>
                <th>Report</th>
              </tr>
            </thead>
            <tbody>
              {items.map((r) => (
                <Row key={r.id} r={r} />
              ))}
            </tbody>
          </table>
        </div>
      )}
      {data && data.items.length > 0 && items.length === 0 && (
        <p className="muted" style={{ marginTop: 12 }}>
          No analyses match this filter.
        </p>
      )}
    </div>
  );
}

function Stat({ label, value, note }: { label: string; value: number; note?: string }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value.toLocaleString()}</div>
      {note && <div className="stat-note">{note}</div>}
    </div>
  );
}

function Row({ r }: { r: HistoryItem }) {
  return (
    <tr>
      <td style={{ whiteSpace: "nowrap" }}>{when(r.created_at)}</td>
      <td style={{ maxWidth: 240 }}>
        <div className="file-name" title={r.file_name ?? ""}>
          {r.file_name ?? "uploaded image"}
        </div>
        <div className="file-meta" title={r.file_sha256}>
          SHA-256 {r.file_sha256.slice(0, 12)}…
        </div>
      </td>
      <td>
        {r.accepted ? (
          <>
            {r.top_display_name}
            {r.plane_type && <div className="file-meta">{r.plane_type} plane</div>}
          </>
        ) : (
          <span className="muted">Not classified</span>
        )}
      </td>
      <td className="num">{r.accepted ? pct(r.top_probability) : "–"}</td>
      <td>
        {!r.accepted ? (
          <span className="pill hold">
            <Info size={13} aria-hidden="true" /> Not a brain plane
          </span>
        ) : r.referred ? (
          <span className="pill refer">
            <AlertTriangle size={13} aria-hidden="true" /> Refer
          </span>
        ) : (
          <span className="pill clear">
            <CheckCircle2 size={13} aria-hidden="true" /> No referral
          </span>
        )}
      </td>
      <td title={r.clinician_notes ?? ""}>
        {r.clinician_decision ? (
          <>
            {DECISION_TEXT[r.clinician_decision]}
            {r.clinician_name && <div className="file-meta">{r.clinician_name}</div>}
          </>
        ) : (
          <span className="muted">Not recorded</span>
        )}
      </td>
      <td>
        {r.report_available ? (
          <a className="btn btn-quiet" href={api.reportUrl(r.id, true)} download>
            <Download size={14} aria-hidden="true" /> PDF
          </a>
        ) : (
          <span className="muted small" title="Reports keep the images in memory only, so they are available until the app restarts.">
            Expired
          </span>
        )}
      </td>
    </tr>
  );
}
