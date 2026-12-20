import { AlertTriangle, Info } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import { api, pct, type Json, type ModelInfo } from "../api";
import { BarRows, ComparisonDots, ConfusionMatrix, Reliability, ShareMatrix, ThresholdCurve } from "../charts/Charts";

// Every number on this page is read from reports/*.json, written by the named scripts.

function Source({ children }: { children: ReactNode }) {
  return <p className="source">Source: {children}</p>;
}

function NotYet({ what }: { what: string }) {
  return (
    <div className="not-measured">
      <div>
        <strong>Not measured yet.</strong>
        <br />
        {what}
      </div>
    </div>
  );
}

function ci(c: [number, number] | undefined): string {
  if (!c || c.some((v) => v === null || Number.isNaN(v))) return "";
  return `95% CI ${pct(c[0])} to ${pct(c[1])}`;
}

/** Picture counts are picture-weighted, so they can be fractional; show whole numbers as such. */
function count(v: number | undefined | null): string {
  if (v === undefined || v === null || Number.isNaN(v)) return "–";
  return Math.abs(v - Math.round(v)) < 0.05 ? String(Math.round(v)) : v.toFixed(1);
}

function n(v: number | undefined | null, digits = 0): string {
  if (v === undefined || v === null || Number.isNaN(v)) return "–";
  return v.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

export default function ModelPage() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .modelInfo()
      .then(setInfo)
      .catch((e) => setError(e instanceof Error ? e.message : "Could not load the model reports."));
  }, []);

  if (error)
    return (
      <div className="page">
        <div className="banner error" role="alert">
          <AlertTriangle size={20} aria-hidden="true" />
          <div>
            <h3>Model reports unavailable</h3>
            <p>{error}</p>
          </div>
        </div>
      </div>
    );
  if (!info) return <div className="page muted">Loading the evaluation reports…</div>;

  const t: Json = info.test;
  const version = info.version;
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>How well the model works</h1>
          <p>
            Measured on held-out test scans that the model never saw while it was trained or tuned, in a
            single evaluation run. Each block names the script that produced its numbers.
          </p>
        </div>
      </div>

      {version && (
        <p className="small muted" style={{ marginTop: -10 }}>
          Model in use: <strong style={{ color: "var(--ink)" }}>{version.arch_display_name}</strong>, version{" "}
          <span className="num">{version.model_version}</span>.
        </p>
      )}

      <Headline t={t} />
      <PerClass t={t} />
      <Referral t={t} threshold={info.threshold} />
      <Calibration t={t} calibration={info.calibration} />
      <Selection validation={info.validation} selection={info.selection} latency={info.latency} test={t} />
      <PlaneCheck t={t} planeVal={info.plane_check} />
      <PlaneType test={info.plane_type_test} val={info.plane_type_val} />
      <Data dataset={info.dataset} />
      <Limitations t={t} dataset={info.dataset} />
    </div>
  );
}

/* ---------------------------------------------------------------- headline */

function Headline({ t }: { t: Json }) {
  if (!t)
    return (
      <section className="section">
        <h2>Results on the test set</h2>
        <NotYet what="The one-time test evaluation (scripts/evaluate.py) has not been run for this model." />
      </section>
    );
  const r = t.referral;
  const c = t.ci95 ?? {};
  return (
    <section className="section" aria-labelledby="h-headline">
      <h2 id="h-headline">Results on the test set</h2>
      <p className="lede">
        {n(t.test_pictures)} distinct test pictures from {n(t.test_cases)} cases ({n(t.test_files)} image files;
        each picture counts once however many copies the dataset holds). Ranges are 95% confidence intervals from
        resampling whole cases, so they show how much these numbers could move with a different set of patients.
      </p>
      <div className="figures">
        <div className="figure">
          <div className="figure-label">Abnormal scans referred</div>
          <div className="figure-value num">{pct(r.sensitivity)}</div>
          <div className="figure-ci num">{ci(c.referral_sensitivity)}</div>
          <p className="figure-note">
            The referral rule sent {count(r.abnormal_pictures - r.missed_abnormal_pictures)} of{" "}
            {count(r.abnormal_pictures)} abnormal pictures to a specialist.
          </p>
        </div>
        <div className="figure">
          <div className="figure-label">Normal scans not referred</div>
          <div className="figure-value num">{pct(r.specificity)}</div>
          <div className="figure-ci num">{ci(c.referral_specificity)}</div>
          <p className="figure-note">Share of normal pictures the rule did not send on.</p>
        </div>
        <div className="figure">
          <div className="figure-label">Exact class correct (16 classes)</div>
          <div className="figure-value num">{pct(t.accuracy)}</div>
          <div className="figure-ci num">{ci(c.accuracy)}</div>
          <p className="figure-note">
            Macro-F1 {n(t.macro_f1, 2)} over the {t.macro_f1_classes?.length} classes present in the test set.
          </p>
        </div>
        <div className="figure">
          <div className="figure-label">Normal vs abnormal (model only)</div>
          <div className="figure-value num" style={{ fontSize: 30 }}>
            {pct(t.normal_vs_abnormal.sensitivity)} / {pct(t.normal_vs_abnormal.specificity)}
          </div>
          <div className="figure-ci num">sensitivity / specificity, AUC {n(t.normal_vs_abnormal.auc, 3)}</div>
          <p className="figure-note">
            Abnormal means the top class is not normal, before the confidence threshold. Probably flattered: all normal
            pictures come from one hospital dataset and all anomalies from another, so the model can partly tell them
            apart by image source.
          </p>
        </div>
        <div className="figure">
          <div className="figure-label">Time per scan, development laptop</div>
          <div className="figure-value num">{n(t.latency_full_pipeline?.threads_4?.median_ms / 1000, 2)} s</div>
          <div className="figure-ci num">
            median with 4 CPU threads, 95th percentile {n(t.latency_full_pipeline?.threads_4?.p95_ms / 1000, 2)} s
          </div>
          <p className="figure-note">
            Whole pipeline, from file to heatmap, measured during the test run (before the plane-type model was added).
            Target: under 2 s. To time the current version on the computer you are using, run benchmark.bat in the app
            folder.
          </p>
        </div>
        <div className="figure">
          <div className="figure-label">Heatmap inside the scan</div>
          <div className="figure-value num">{pct(t.gradcam?.energy_inside_scan_mean)}</div>
          <div className="figure-ci num">average share of heatmap energy inside the scan area</div>
          <p className="figure-note">
            A check that the model looks at the scan, not at text or the background. It does not show that it looks at
            the lesion: by eye, fewer than half of the test heatmaps sit on brain structures inside the skull.
          </p>
        </div>
      </div>
      <p className="small muted" style={{ marginTop: 10 }}>
        For context, Xie et al. (2020) reported 96.9% sensitivity and 95.9% specificity for normal vs abnormal on a
        large private hospital dataset. That is not a like-for-like comparison: different images, and far more of them.
      </p>
      <Source>
        <code>reports/test_metrics.json</code> from <code>scripts/evaluate.py</code>, evaluated {t.evaluated?.replace("T", " ")}
      </Source>
    </section>
  );
}

/* ---------------------------------------------------------------- per class */

function PerClass({ t }: { t: Json }) {
  if (!t) return null;
  const classes: Json[] = t.classes;
  const names = classes.map((c) => c.display_name);
  return (
    <section className="section" aria-labelledby="h-perclass">
      <h2 id="h-perclass">Class by class</h2>
      <p className="lede">
        Recall is the share of a class's test pictures that the model named correctly. Classes with no test picture
        cannot be measured; with one or two pictures, a single scan swings the number by 50 to 100 points, so read
        those as anecdotes.
      </p>
      <div className="grid-2 grid-wide-right">
        <div className="card">
          <h3>Recall by class</h3>
          <p className="sub">Test pictures in brackets</p>
          <BarRows
            rows={classes.map((c) => ({
              label: c.display_name,
              value: c.measurable ? c.recall : null,
              count: `(${n(c.test_pictures)})`,
              note: "no test pictures",
            }))}
          />
        </div>
        <div className="card">
          <h3>Confusion matrix</h3>
          <p className="sub">Hover a cell for the share and count</p>
          <ConfusionMatrix names={names} matrix={t.confusion_pictures} />
        </div>
      </div>
      <Source>
        <code>reports/test_metrics.json</code> from <code>scripts/evaluate.py</code>
      </Source>
    </section>
  );
}

/* ---------------------------------------------------------------- referral */

function Referral({ t, threshold }: { t: Json; threshold: Json }) {
  const missed = t ? Object.entries(t.referral.missed_by_class as Record<string, number>).filter(([, v]) => v > 0) : [];
  const display = (folder: string) => t?.classes.find((c: Json) => c.folder === folder)?.display_name ?? folder;
  return (
    <section className="section" aria-labelledby="h-referral">
      <h2 id="h-referral">The referral rule</h2>
      <p className="lede">
        Refer when the top class is not normal, or when "normal" comes with a confidence below the threshold. Missing
        an abnormal scan costs more than an extra referral, so the threshold is the lowest value that refers at least{" "}
        {threshold ? pct(threshold.target_sensitivity) : "97%"} of abnormal validation pictures, but never below{" "}
        {threshold?.floor !== undefined ? pct(threshold.floor) : "50%"}: under that, the calibrated chance of some
        anomaly is larger than the chance of normal, even when normal is the single most likely class.
      </p>
      <div className="grid-2">
        <div className="card">
          <h3>Trade-off on validation scans</h3>
          <p className="sub">
            {threshold
              ? threshold.reached
                ? `Chosen threshold ${pct(threshold.chosen.threshold)}: ${pct(threshold.chosen.sensitivity)} of abnormal and ${pct(threshold.chosen.normal_referred)} of normal validation pictures referred.${threshold.floor_applied ? ` The ${pct(threshold.target_sensitivity)} rule alone gave ${pct(threshold.rule_threshold)}, because no abnormal validation picture was called normal; the ${pct(threshold.floor)} floor applies.` : ""}`
                : `The target was not reachable on validation; the highest threshold was used (${pct(threshold.chosen.threshold)}).`
              : ""}
          </p>
          {threshold ? (
            <ThresholdCurve curve={threshold.curve} chosen={threshold.chosen.threshold} />
          ) : (
            <NotYet what="scripts/choose_threshold.py has not been run." />
          )}
          <Source>
            <code>reports/referral_threshold.json</code> from <code>scripts/choose_threshold.py</code>
          </Source>
        </div>
        <div className="card">
          <h3>On the test set</h3>
          {t ? (
            <>
              <p className="sub">
                {pct(t.referral.referral_rate)} of test pictures referred. Abnormal pictures not referred:{" "}
                {count(t.referral.missed_abnormal_pictures)} of {count(t.referral.abnormal_pictures)}.
              </p>
              {missed.length > 0 ? (
                <BarRows
                  max={Math.max(...missed.map(([, v]) => v))}
                  format={(v) => n(v, 1)}
                  rows={missed.map(([k, v]) => ({ label: display(k), value: v }))}
                />
              ) : (
                <p style={{ marginTop: 12 }}>No abnormal test picture was missed by the rule.</p>
              )}
              <p className="small muted" style={{ marginTop: 10 }}>
                Bars: missed abnormal pictures by true class (picture-weighted).
              </p>
            </>
          ) : (
            <NotYet what="Run scripts/evaluate.py." />
          )}
          <Source>
            <code>reports/test_metrics.json</code>
          </Source>
        </div>
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------- calibration */

function Calibration({ t, calibration }: { t: Json; calibration: Json }) {
  return (
    <section className="section" aria-labelledby="h-cal">
      <h2 id="h-cal">Can the confidence be trusted?</h2>
      <p className="lede">
        Raw network scores are usually over-confident. Temperature scaling, fitted on validation scans, rescales them
        so that "80% confident" should be right about 80% of the time. Expected calibration error (ECE) measures the
        gap; lower is better.
      </p>
      {calibration ? (
        <div className="grid-2">
          <div className="card">
            <h3>Validation, after scaling</h3>
            <p className="sub num">
              Temperature {n(calibration.temperature, 2)}. ECE {n(calibration.ece_before, 3)} before,{" "}
              {n(calibration.ece_after, 3)} after.
            </p>
            <Reliability diagram={calibration.reliability_after} title="Reliability diagram, validation, after scaling" />
            <Source>
              <code>reports/calibration.json</code> from <code>scripts/calibrate.py</code>
            </Source>
          </div>
          <div className="card">
            <h3>Test set</h3>
            {t ? (
              <>
                <p className="sub num">ECE {n(t.ece_test, 3)} with the validation temperature.</p>
                <Reliability diagram={t.reliability_test} title="Reliability diagram, test set" />
              </>
            ) : (
              <NotYet what="Run scripts/evaluate.py." />
            )}
            <p className="small muted" style={{ marginTop: 6 }}>
              Bars on the dashed diagonal are perfectly calibrated. Bins hold few pictures, so expect noise.
            </p>
          </div>
        </div>
      ) : (
        <NotYet what="scripts/calibrate.py has not been run." />
      )}
    </section>
  );
}

/* ---------------------------------------------------------------- model selection */

function Selection({ validation, selection, latency, test }: { validation: Json; selection: Json; latency: Json; test: Json }) {
  const archs: string[] = validation?.order ?? [];
  const rows = archs.map((a) => {
    const v = validation.architectures[a];
    return {
      label: v.display_name,
      mean: v.val_macro_f1_mean,
      sd: v.val_macro_f1_sd,
      seeds: v.val_macro_f1,
      chosen: selection?.chosen_arch === a,
      latency: latency?.architectures?.[a]?.threads_4?.median_ms,
    };
  });
  const cmp: Record<string, Json> = test?.comparison_models ?? {};
  const nameOf = (a: string) => validation?.architectures?.[a]?.display_name ?? a;
  const better = test
    ? Object.entries(cmp)
        .filter(([, m]) => m.accuracy > test.accuracy || m.macro_f1 > test.macro_f1)
        .map(([a, m]) => ({ name: nameOf(a), m }))
    : [];
  const insideCi =
    test?.ci95?.accuracy && test?.ci95?.macro_f1
      ? better.every(
          ({ m }) =>
            m.accuracy >= test.ci95.accuracy[0] &&
            m.accuracy <= test.ci95.accuracy[1] &&
            m.macro_f1 >= test.ci95.macro_f1[0] &&
            m.macro_f1 <= test.ci95.macro_f1[1],
        )
      : false;
  return (
    <section className="section" aria-labelledby="h-select">
      <h2 id="h-select">How the model was chosen</h2>
      <p className="lede">
        Six architectures, three training runs each with different random seeds. The rule, fixed before training: the
        best mean validation macro-F1 among models under 2 seconds per scan on 4 CPU threads; if others are within one
        standard deviation of the best, take the fastest of them.
      </p>
      {validation ? (
        <div className="grid-2">
          <div className="card">
            <h3>Validation macro-F1 by architecture</h3>
            <p className="sub">Bar: mean of 3 seeds. Dots: each seed. Line: one standard deviation.</p>
            <ComparisonDots rows={rows} />
            <Source>
              <code>reports/val_comparison.json</code> from <code>scripts/compare_runs.py</code>;{" "}
              <code>reports/selection.json</code> from <code>scripts/select_model.py</code>
            </Source>
          </div>
          <div className="card">
            <h3>Size and speed</h3>
            <p className="sub">Classifier only, ONNX Runtime on the CPU, one image</p>
            <table className="data" style={{ marginTop: 10 }}>
              <thead>
                <tr>
                  <th>Architecture</th>
                  <th className="num">Parameters</th>
                  <th className="num">2 threads</th>
                  <th className="num">4 threads</th>
                </tr>
              </thead>
              <tbody>
                {archs.map((a) => {
                  const l = latency?.architectures?.[a];
                  return (
                    <tr key={a}>
                      <td style={{ fontWeight: selection?.chosen_arch === a ? 650 : 400 }}>
                        {validation.architectures[a].display_name}
                        {selection?.chosen_arch === a && <span className="pill clear" style={{ marginLeft: 8 }}>chosen</span>}
                      </td>
                      <td className="num">{l ? `${n(l.parameters_millions, 1)} M` : "–"}</td>
                      <td className="num">{l ? `${n(l.threads_2.median_ms)} ms` : "–"}</td>
                      <td className="num">{l ? `${n(l.threads_4.median_ms)} ms` : "–"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <Source>
              <code>reports/latency_candidates.json</code> from <code>scripts/benchmark_latency.py</code>
            </Source>
          </div>
        </div>
      ) : (
        <NotYet what="The training sweep has not finished (scripts/sweep.py, then scripts/compare_runs.py)." />
      )}
      {Object.keys(cmp).length > 0 && (
        <div className="card" style={{ marginTop: 16 }}>
          <h3>Baseline against transfer learning, on the test set</h3>
          <p className="sub">
            Best seed of each, same test pictures, no referral threshold. The chosen model runs through the app's own
            ONNX pipeline; the others in PyTorch.
          </p>
          <table className="data" style={{ marginTop: 10 }}>
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">Accuracy</th>
                <th className="num">Macro-F1</th>
                <th className="num">Sensitivity</th>
                <th className="num">Specificity</th>
                <th className="num">AUC</th>
              </tr>
            </thead>
            <tbody>
              {test && (
                <tr>
                  <td style={{ fontWeight: 650 }}>
                    {nameOf(test.arch)}
                    <span className="pill clear" style={{ marginLeft: 8 }}>chosen</span>
                  </td>
                  <td className="num">{pct(test.accuracy)}</td>
                  <td className="num">{n(test.macro_f1, 2)}</td>
                  <td className="num">{pct(test.normal_vs_abnormal.sensitivity)}</td>
                  <td className="num">{pct(test.normal_vs_abnormal.specificity)}</td>
                  <td className="num">{n(test.normal_vs_abnormal.auc, 3)}</td>
                </tr>
              )}
              {Object.entries(cmp).map(([a, r]) => (
                <tr key={a}>
                  <td>{nameOf(a)}</td>
                  <td className="num">{pct(r.accuracy)}</td>
                  <td className="num">{n(r.macro_f1, 2)}</td>
                  <td className="num">{pct(r.sensitivity)}</td>
                  <td className="num">{pct(r.specificity)}</td>
                  <td className="num">{n(r.auc, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {better.length > 0 && (
            <p className="small" style={{ marginTop: 10, maxWidth: 820 }}>
              On this test set {better.map((b) => b.name).join(" and ")} scored higher than the chosen model.{" "}
              {insideCi
                ? "Its scores lie inside the chosen model's 95% confidence intervals, so with so few test pictures the difference may be chance."
                : "At least one score lies outside the chosen model's 95% confidence intervals."}{" "}
              The choice was not changed after seeing this: picking the model on test results would be tuning on the test
              set.
            </p>
          )}
          <Source>
            <code>reports/test_metrics.json</code> (comparison_models) from <code>scripts/evaluate.py</code>
          </Source>
        </div>
      )}
    </section>
  );
}

/* ---------------------------------------------------------------- plane check */

function PlaneCheck({ t, planeVal }: { t: Json; planeVal: Json }) {
  const ext = t?.plane_check?.fetal_planes_db_test;
  const perPlane: [string, Json][] = ext ? Object.entries(ext.per_plane_accepted) : [];
  return (
    <section className="section" aria-labelledby="h-plane">
      <h2 id="h-plane">The brain-plane check</h2>
      <p className="lede">
        Before classifying, a second small network checks that the image is an axial fetal brain view. It was trained
        on FETAL_PLANES_DB (other planes as negatives) and tested on patients it never saw.
      </p>
      {ext ? (
        <div className="grid-2">
          <div className="card">
            <h3>On held-out patients</h3>
            <p className="sub num">
              {n(ext.patients)} patients, {n(ext.brain_images)} brain and {n(ext.other_images)} other images. AUC{" "}
              {n(ext.auc, 4)}.
            </p>
            <BarRows
              rows={[
                { label: "Brain views accepted", value: ext.brain_accepted },
                { label: "Other views rejected", value: ext.other_rejected },
                { label: "Study test scans accepted", value: t.plane_check.roboflow_test_accepted },
              ]}
              format={(v) => pct(v, 1)}
            />
            <Source>
              <code>reports/test_metrics.json</code> from <code>scripts/evaluate.py</code>
            </Source>
          </div>
          <div className="card">
            <h3>Accepted, by plane</h3>
            <p className="sub">Share of each FETAL_PLANES_DB test plane let through</p>
            <BarRows
              rows={perPlane.map(([plane, v]) => ({ label: plane, value: v.accepted, count: `(${n(v.images)})` }))}
              format={(v) => pct(v, 1)}
            />
          </div>
        </div>
      ) : planeVal ? (
        <div className="card" style={{ marginTop: 16 }}>
          <h3>On validation patients</h3>
          <BarRows
            rows={[
              { label: "Brain views accepted", value: planeVal.best.fpdb_val_brain_accepted },
              { label: "Other views rejected", value: planeVal.best.fpdb_val_other_rejected },
              { label: "Study validation scans accepted", value: planeVal.best.roboflow_val_accepted },
            ]}
            format={(v) => pct(v, 1)}
          />
          <p className="small muted" style={{ marginTop: 8 }}>
            Test-set figures appear after the one-time evaluation.
          </p>
          <Source>
            <code>reports/plane_check_val.json</code> from <code>scripts/train_plane_check.py</code>
          </Source>
        </div>
      ) : (
        <NotYet what="scripts/train_plane_check.py has not been run." />
      )}
    </section>
  );
}

/* ---------------------------------------------------------------- plane type */

/** The largest off-diagonal share of a row-normalised matrix: the commonest mistake. */
function commonestMistake(names: string[], m: number[][]): string | null {
  let bi = -1;
  let bj = -1;
  let share = 0;
  for (let i = 0; i < m.length; i++) {
    const total = m[i].reduce((a, b) => a + b, 0);
    if (total === 0) continue;
    for (let j = 0; j < m[i].length; j++) {
      if (i !== j && m[i][j] / total > share) [bi, bj, share] = [i, j, m[i][j] / total];
    }
  }
  if (bi < 0) return null;
  const [i, j] = [bi, bj];
  return `The commonest mistake: ${pct(share)} of ${names[i].toLowerCase()} images were named ${names[j].toLowerCase()}.`;
}

function PlaneType({ test, val }: { test: Json; val: Json }) {
  if (!test && !val) return null; // the plane-type model is optional
  const names: string[] = test?.classes ?? val?.classes ?? [];
  const valAfter = val?.val_after_temperature;
  const rf: Record<string, number> | undefined = test?.roboflow_named_share;
  const total = test ? Object.values(test.images as Record<string, number>).reduce((a, b) => a + b, 0) : 0;
  return (
    <section className="section" aria-labelledby="h-planetype">
      <h2 id="h-planetype">Naming the plane</h2>
      <p className="lede">
        Once the plane check accepts a scan, a third small network names the standard axial view: trans-thalamic,
        trans-ventricular or trans-cerebellar. Each anomaly is judged on particular planes, so the plane shows what the
        suggestion was based on. It learned from FETAL_PLANES_DB's own plane labels, was chosen on validation patients
        and was tested once on patients it never saw.
      </p>
      {test ? (
        <>
          <div className="grid-2">
            <div className="card">
              <h3>On held-out patients</h3>
              <p className="sub num">
                {n(test.patients)} patients, {n(total)} images. Accuracy {pct(test.accuracy, 1)} ({ci(test.ci95?.accuracy)}),
                macro-F1 {n(test.macro_f1, 3)}, ECE {n(test.ece, 3)}.
              </p>
              <BarRows
                rows={names.map((nm, i) => ({
                  label: nm,
                  value: test.per_class.recall[i],
                  count: `(${n(test.images[nm])})`,
                }))}
                format={(v) => pct(v, 1)}
              />
              <p className="small muted" style={{ marginTop: 8 }}>
                Share of each plane named correctly (recall), with the number of test images.
              </p>
              <Source>
                <code>reports/plane_type_test.json</code> from <code>scripts/evaluate_plane_type.py</code>, run once
              </Source>
            </div>
            <div className="card">
              <h3>Where it goes wrong</h3>
              <p className="sub">Share of each true plane, test images</p>
              <ShareMatrix names={names} matrix={test.confusion} rowsLabel="true plane" colsLabel="plane named by the model" />
              <p className="small" style={{ marginTop: 6 }}>
                {commonestMistake(names, test.confusion)}
              </p>
            </div>
          </div>
          <div className="card" style={{ marginTop: 16 }}>
            <h3>What these numbers do and do not cover</h3>
            <ul className="limitations" style={{ marginTop: 6 }}>
              {valAfter && (
                <li>
                  On the validation patients used to choose it: accuracy {pct(valAfter.accuracy, 1)}, macro-F1{" "}
                  {n(valAfter.macro_f1, 3)}.
                </li>
              )}
              <li>
                Tested on FETAL_PLANES_DB images only. The study's own scans carry no plane labels, so its accuracy there
                is not measured.
              </li>
              {rf && (
                <li>
                  On the study's {n(test.roboflow_pictures)} test pictures it named{" "}
                  {names.map((nm) => `${pct(rf[nm], rf[nm] < 0.01 ? 1 : 0)} ${nm.toLowerCase()}`).join(", ").replace(/, ([^,]*)$/, " and $1")}.
                  That is a description, not an accuracy; it may reflect a difference between the two image sources.
                </li>
              )}
            </ul>
            <Source>
              <code>reports/plane_type_val.json</code> from <code>scripts/train_plane_type.py</code>;{" "}
              <code>reports/plane_type_test.json</code> from <code>scripts/evaluate_plane_type.py</code>
            </Source>
          </div>
        </>
      ) : (
        <div className="card" style={{ marginTop: 16 }}>
          <h3>On validation patients</h3>
          {valAfter && (
            <p className="sub num">
              Accuracy {pct(valAfter.accuracy, 1)}, macro-F1 {n(valAfter.macro_f1, 3)}.
            </p>
          )}
          <p className="small muted">Test-set figures appear after the one-time evaluation.</p>
          <Source>
            <code>reports/plane_type_val.json</code> from <code>scripts/train_plane_type.py</code>
          </Source>
        </div>
      )}
    </section>
  );
}

/* ---------------------------------------------------------------- data */

function Data({ dataset }: { dataset: Json }) {
  if (!dataset) return null;
  const per: [string, Json][] = Object.entries(dataset.per_class);
  const tot = dataset.totals;
  const used = tot.split.train.images + tot.split.val.images + tot.split.test.images;
  return (
    <section className="section" aria-labelledby="h-data">
      <h2 id="h-data">The data behind it</h2>
      <p className="lede">
        {n(tot.files)} image files in the public dataset turned out to be {n(used)} distinct pictures once flipped,
        resized and augmented copies were grouped, from about {n(tot.cases)} cases. Pictures from the same case stay in
        the same split, so the test set holds only unseen cases.
      </p>
      <div className="table-wrap" style={{ marginTop: 16 }}>
        <table className="data">
          <thead>
            <tr>
              <th>Class</th>
              <th className="num">Files</th>
              <th className="num">Distinct pictures</th>
              <th className="num">Train</th>
              <th className="num">Validation</th>
              <th className="num">Test</th>
            </tr>
          </thead>
          <tbody>
            {per.map(([folder, c]) => (
              <tr key={folder}>
                <td>{c.display_name}</td>
                <td className="num">{n(c.files)}</td>
                <td className="num">{n(c.images - (c.excluded_images ?? 0))}</td>
                <td className="num">{n(c.split.train.images)}</td>
                <td className="num" style={{ color: c.split.val.images === 0 ? "var(--ink-3)" : undefined }}>
                  {n(c.split.val.images)}
                </td>
                <td className="num" style={{ color: c.split.test.images === 0 ? "var(--ink-3)" : undefined }}>
                  {n(c.split.test.images)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Source>
        <code>reports/data_summary.json</code> from <code>scripts/build_splits.py</code> (details in{" "}
        <code>docs/dataset_card.md</code>)
      </Source>
    </section>
  );
}

/* ---------------------------------------------------------------- limitations */

function Limitations({ t, dataset }: { t: Json; dataset: Json }) {
  const single = dataset ? Object.values(dataset.per_class as Record<string, Json>).filter((c) => c.cases === 1).length : null;
  const unmeasured = t ? (t.classes as Json[]).filter((c) => !c.measurable).length : null;
  return (
    <section className="section" aria-labelledby="h-limits">
      <h2 id="h-limits">Limitations, stated plainly</h2>
      <div className="banner hold" style={{ maxWidth: 860 }}>
        <Info size={20} aria-hidden="true" />
        <div>
          <h3>A research prototype, not a medical device</h3>
          <p>It has not been validated clinically. The model suggests; the clinician decides.</p>
        </div>
      </div>
      <ul className="limitations">
        <li>
          The data is one small public collection.
          {single !== null && ` ${single} of the 16 classes come from a single case each`}
          {unmeasured !== null && `, and ${unmeasured} classes have no test picture at all, so their accuracy is unknown`}.
        </li>
        <li>
          Every normal picture comes from one public hospital dataset (FETAL_PLANES_DB) and every anomaly from another
          source, so the model can partly learn which source an image came from instead of its anatomy. The
          normal-vs-abnormal and referral figures above are probably better than real screening would be.
        </li>
        <li>There are no patient identifiers; cases were reconstructed from file names and image similarity.</li>
        <li>
          Test-set confidence intervals are wide because there are few test cases. A larger, multi-hospital dataset is
          needed before any claim of clinical performance.
        </li>
        <li>
          The heatmap shows where the model looked, not why. It can highlight the right region for the wrong reason.
        </li>
        <li>Only single axial brain images are supported; video, 3D and other planes are rejected or out of scope.</li>
      </ul>
    </section>
  );
}
