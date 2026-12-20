"""Write docs/results.md from the JSON reports. Every number in it is read from reports/*.json;
the script that produced each file is named next to its numbers. Anything missing is reported as
"not measured yet".

Usage: uv run python scripts/make_results_md.py
"""

from __future__ import annotations

from fetalscan.io_utils import read_json, write_text
from fetalscan.paths import DOCS_DIR, REPORTS_DIR

NOT_YET = "_Not measured yet._"


def load(name: str) -> dict | None:
    path = REPORTS_DIR / name
    return read_json(path) if path.is_file() else None


def pct(x: float | None, digits: int = 1) -> str:
    if x is None or x != x:  # None or NaN
        return "n/a"
    return f"{100 * x:.{digits}f} %"


def ci(c: list | None, digits: int = 1) -> str:
    if not c or any(v is None or v != v for v in c):
        return "n/a"
    return f"{100 * c[0]:.{digits}f} to {100 * c[1]:.{digits}f} %"


def ci_score(c: list | None, digits: int = 3) -> str:
    if not c or any(v is None or v != v for v in c):
        return "n/a"
    return f"{c[0]:.{digits}f} to {c[1]:.{digits}f}"


def num(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None or x != x else f"{x:.{digits}f}"


def section_data(lines: list[str], data: dict | None) -> None:
    lines += ["## 1. Data", ""]
    if not data:
        lines += [NOT_YET, ""]
        return
    t = data["totals"]
    sp = t["split"]
    used = sum(v["images"] for v in sp.values())
    single = [c["display_name"] for c in data["per_class"].values() if c["cases"] == 1]
    lines += [
        f"Source: `reports/data_summary.json` ({data['generated_by']}); details in "
        "[dataset_card.md](dataset_card.md).",
        "",
        f"- {t['files']:,} image files grouped into **{used} distinct pictures** "
        f"({t['excluded_images']} more excluded for conflicting labels) from about {t['cases']} cases.",
        f"- Grouped split (no case in two splits), seed {data['seed']}: train {sp['train']['images']} "
        f"pictures / {sp['train']['cases']} cases, validation {sp['val']['images']} / "
        f"{sp['val']['cases']}, test {sp['test']['images']} / {sp['test']['cases']}.",
        f"- {len(single)} classes come from a single case each ({', '.join(single)}). They are kept "
        "(16-class scope agreed on 2026-12-20) but cannot be measured on validation or test.",
        "- Metrics weight each file by 1 / (copies of its picture), so every picture counts once.",
        "",
    ]


def section_validation(lines, comparison, selection, latency) -> None:
    lines += ["## 2. Model comparison on validation (model selection)", ""]
    if not comparison:
        lines += [NOT_YET, ""]
        return
    lines += [
        "Source: `reports/val_comparison.json` (scripts/compare_runs.py), "
        "`reports/latency_candidates.json` (scripts/benchmark_latency.py), "
        "`reports/selection.json` (scripts/select_model.py). Figure: "
        "[val_macro_f1.png](../reports/figures/val_macro_f1.png).",
        "",
        "| Model | Val macro-F1 (mean ± SD, 3 seeds) | Seeds | Val accuracy | Best epoch | "
        "Train min | CPU ms (4 threads) | Params (M) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arch in comparison["order"]:
        a = comparison["architectures"][arch]
        lat = (latency or {}).get("architectures", {}).get(arch)
        lines.append(
            f"| {a['display_name']}{' **(chosen)**' if selection and selection['chosen_arch'] == arch else ''} "
            f"| {num(a['val_macro_f1_mean'], 3)} ± {num(a['val_macro_f1_sd'], 3)} "
            f"| {', '.join(num(v, 3) for v in a['val_macro_f1'])} "
            f"| {pct(a['val_accuracy_mean'])} | {a['best_epoch_mean']:.0f} "
            f"| {a['train_minutes_mean']:.1f} "
            f"| {num(lat['threads_4']['median_ms'], 0) if lat else 'n/a'} "
            f"| {num(lat['parameters_millions'], 1) if lat else 'n/a'} |"
        )
    lines.append("")
    if latency:
        lines += [
            f"Latency: {latency['what']}; CPU affinity {latency['affinity_cpus']} logical CPUs "
            f"({latency['cpu']}).",
            "",
        ]
    if selection:
        lines += [
            f"**Rule (fixed before training):** {selection['rule']}",
            "",
            f"**Chosen:** {comparison['architectures'][selection['chosen_arch']]['display_name']}, "
            f"seed {selection['chosen_seed']} (`{selection['checkpoint']}`). Highest mean: "
            f"{selection['top_by_val_macro_f1']}; within one SD of it: "
            f"{', '.join(selection['within_one_sd_of_top'])}.",
            "",
        ]


def section_calibration(lines, cal, thr, data) -> None:
    n_val = data["totals"]["split"]["val"]["images"] if data else None
    lines += ["## 3. Calibration and the referral threshold (validation)", ""]
    if cal:
        lines += [
            "Source: `reports/calibration.json` (scripts/calibrate.py). Figure: "
            "[reliability_val.png](../reports/figures/reliability_val.png).",
            "",
            f"- Temperature T = {num(cal['temperature'], 3)} fitted on validation logits "
            f"(picture-weighted NLL {num(cal['nll_before'], 3)} -> {num(cal['nll_after'], 3)}).",
            f"- Expected calibration error ({cal['bins']} bins): {num(cal['ece_before'], 3)} before, "
            f"{num(cal['ece_after'], 3)} after. "
            + (f"With {n_val} validation pictures" if n_val else "With so few validation pictures")
            + " the bins are sparse, so ECE is a rough guide.",
            "",
        ]
    else:
        lines += [NOT_YET, ""]
    if thr:
        c = thr["chosen"]
        lines += [
            "Source: `reports/referral_threshold.json` (scripts/choose_threshold.py). Figure: "
            "[referral_tradeoff_val.png](../reports/figures/referral_tradeoff_val.png).",
            "",
            "Rule: refer if the top class is not normal, or if normal is suggested with a calibrated "
            f"confidence below the threshold. The threshold is the smallest value whose validation "
            f"sensitivity (abnormal pictures referred) is at least {pct(thr['target_sensitivity'], 0)}"
            + (f", but at least {num(thr['floor'], 2)} (see below)." if "floor" in thr else "."),
            "",
            f"- Target reached on validation: {'yes' if thr['reached'] else 'no'}. Chosen threshold "
            f"**{num(c['threshold'], 3)}**: {pct(c['sensitivity'])} of abnormal and "
            f"{pct(c['normal_referred'])} of normal validation pictures referred "
            f"(overall referral rate {pct(c['referral_rate'])}).",
            *(
                [
                    f"- The {pct(thr['target_sensitivity'], 0)} rule alone gave "
                    f"{num(thr['rule_threshold'], 3)}, because no abnormal validation picture was "
                    f"called normal. A floor of {num(thr['floor'], 2)} applies. {thr['floor_reason']}"
                ]
                if thr.get("floor_applied")
                else []
            ),
            f"- At threshold 0 (refer only non-normal suggestions): sensitivity "
            f"{pct(thr['at_zero_threshold']['sensitivity'])}, normal referred "
            f"{pct(thr['at_zero_threshold']['normal_referred'])}.",
            f"- Validation has only {thr['abnormal_val_pictures']:.0f} abnormal and "
            f"{thr['normal_val_pictures']:.0f} normal pictures, so the threshold is uncertain.",
            "",
        ]
    else:
        lines += [NOT_YET, ""]


def section_test(lines, t, run) -> None:
    lines += ["## 4. Test set (evaluated once)", ""]
    if not t:
        lines += [NOT_YET, ""]
        return
    c = t["ci95"]
    nva = t["normal_vs_abnormal"]
    r = t["referral"]
    total = r["normal_pictures"] + r["abnormal_pictures"]
    lines += [
        f"Source: `reports/test_metrics.json` (scripts/evaluate.py), run once on "
        f"{t['evaluated']}; the marker `reports/test_run.json` records the commit "
        f"({(run or {}).get('git_commit', 'n/a')[:10]}) and the ONNX checksums. The run uses the "
        "shipped ONNX pipeline (decode -> preprocess -> plane check -> classify -> CAM); "
        f"{t['cache_matches_pipeline_files']} of {t['test_files']} files gave exactly the cached "
        "training preprocessing.",
        "",
        f"Test set: {t['test_pictures']} pictures from {t['test_cases']} cases ({t['test_files']} "
        f"files). Model {t['model_version']}, T = {num(t['temperature'], 3)}, referral threshold "
        f"{num(t['referral_threshold'], 3)}. 95 % CIs: 2,000 case-level bootstrap resamples, "
        "stratified by normal/abnormal.",
        "",
        "| Measure | Value | 95 % CI |",
        "|---|---|---|",
        f"| Accuracy, {len(t['classes'])} classes | {pct(t['accuracy'])} | {ci(c.get('accuracy'))} |",
        f"| Macro-F1 over the {len(t['macro_f1_classes'])} classes present | "
        f"{num(t['macro_f1'], 3)} | {ci_score(c.get('macro_f1'))} |",
        f"| Normal vs abnormal: sensitivity (top class not normal) | {pct(nva['sensitivity'])} "
        f"| {ci(c.get('sensitivity'))} |",
        f"| Normal vs abnormal: specificity | {pct(nva['specificity'])} | {ci(c.get('specificity'))} |",
        f"| Normal vs abnormal: ROC AUC (1 - P(normal)) | {num(nva['auc'], 3)} | "
        f"{ci_score(c.get('auc'))} |",
        f"| Referral rule: abnormal referred (sensitivity) | {pct(r['sensitivity'])} | "
        f"{ci(c.get('referral_sensitivity'))} |",
        f"| Referral rule: normal not referred (specificity) | {pct(r['specificity'])} | "
        f"{ci(c.get('referral_specificity'))} |",
        f"| Referral rate | {pct(r['referral_rate'])} | {ci(c.get('referral_rate'))} |",
        f"| Expected calibration error (test) | {num(t['ece_test'], 3)} | |",
        "",
        "**Read the normal-vs-abnormal rows with care.** Every normal picture in this dataset is a "
        "FETAL_PLANES_DB image and every anomaly comes from one other, unnamed source "
        "([dataset_card.md](dataset_card.md), item 2), so a model can separate them partly by "
        "image source (hospital, machine, image style) instead of anatomy. These numbers are "
        "probably flattered and say little about real screening performance.",
        "",
        f'For scale: always answering "normal" would score {pct(r["normal_pictures"] / total)} '
        f"accuracy here ({r['normal_pictures']:.0f} of {total:.0f} test pictures are normal).",
        "",
        f"Missed abnormal pictures (not referred): {r['missed_abnormal_pictures']:.2f} of "
        f"{r['abnormal_pictures']:.0f}"
        + (
            ": "
            + ", ".join(
                f"{_display(t, k)} {v:.2f}" for k, v in r["missed_by_class"].items() if v > 0
            )
            if any(v > 0 for v in r["missed_by_class"].values())
            else ""
        )
        + ".",
        "",
        "Figures: [confusion_matrix_test.png](../reports/figures/confusion_matrix_test.png) "
        "(share of each row), "
        "[confusion_matrix_counts_test.png](../reports/figures/confusion_matrix_counts_test.png) "
        "(picture counts), "
        "[per_class_recall_test.png](../reports/figures/per_class_recall_test.png), "
        "[roc_test.png](../reports/figures/roc_test.png). The Grad-CAM grid "
        "(`reports/figures/scans/gradcam_test_grid.png`) shows dataset images and is kept out of "
        "the repository.",
        "",
        "### Per class (test)",
        "",
        "| Class | Test pictures | Precision | Recall | F1 |",
        "|---|---|---|---|---|",
    ]
    for cl in t["classes"]:
        if cl["measurable"]:
            lines.append(
                f"| {cl['display_name']} | {cl['test_pictures']:.0f} | {pct(cl['precision'], 0)} "
                f"| {pct(cl['recall'], 0)} | {num(cl['f1'], 2)} |"
            )
        else:
            lines.append(f"| {cl['display_name']} | 0 | not measurable | not measurable | |")
    lines += [
        "",
        "Classes with one or two test pictures swing by 50-100 points with a single scan; read "
        "them as anecdotes, not estimates.",
        "",
    ]


def _display(t: dict, folder: str) -> str:
    return next((c["display_name"] for c in t["classes"] if c["folder"] == folder), folder)


def section_compare(lines, t, comparison, selection) -> None:
    lines += ["## 5. Baseline vs transfer learning on the test set (deck slide 15)", ""]
    cmp = (t or {}).get("comparison_models")
    if not cmp:
        lines += [NOT_YET, ""]
        return
    lines += [
        "Source: `reports/test_metrics.json` (comparison_models, scripts/evaluate.py). Best seed of "
        "each architecture by validation macro-F1, PyTorch on the cached test images, no "
        "temperature and no referral threshold (top class only). Selection was done on validation "
        "before this run; these rows did not influence it.",
        "",
        "| Model | Seed | Val macro-F1 | Test accuracy | Test macro-F1 | Sensitivity | "
        "Specificity | AUC |",
        "|---|---|---|---|---|---|---|---|",
    ]
    names = {a: v["display_name"] for a, v in (comparison or {}).get("architectures", {}).items()}
    chosen = names.get(t["arch"], t["arch"])
    nva = t["normal_vs_abnormal"]
    val_chosen = (comparison or {}).get("architectures", {}).get(t["arch"], {})
    seed = (selection or {}).get("chosen_seed")
    seeds = val_chosen.get("seeds", [])
    val_f1 = val_chosen["val_macro_f1"][seeds.index(seed)] if seed in seeds else None
    lines.append(
        f"| {chosen} (chosen; ONNX pipeline, calibrated) | {seed if seed is not None else 'n/a'} "
        f"| {num(val_f1, 3)} | {pct(t['accuracy'])} | {num(t['macro_f1'], 3)} "
        f"| {pct(nva['sensitivity'])} | {pct(nva['specificity'])} | {num(nva['auc'], 3)} |"
    )
    for arch, m in cmp.items():
        lines.append(
            f"| {names.get(arch, arch)} | {m['seed']} | {num(m['val_macro_f1'], 3)} | "
            f"{pct(m['accuracy'])} | {num(m['macro_f1'], 3)} | {pct(m['sensitivity'])} | "
            f"{pct(m['specificity'])} | {num(m['auc'], 3)} |"
        )
    better = [
        names.get(a, a)
        for a, m in cmp.items()
        if m["accuracy"] > t["accuracy"] or m["macro_f1"] > t["macro_f1"]
    ]
    lines.append("")
    if better:
        acc_ci, f1_ci = t["ci95"].get("accuracy"), t["ci95"].get("macro_f1")
        inside = all(
            acc_ci[0] <= m["accuracy"] <= acc_ci[1] and f1_ci[0] <= m["macro_f1"] <= f1_ci[1]
            for a, m in cmp.items()
            if names.get(a, a) in better
        )
        where = (
            "Their scores lie inside the chosen model's 95 % confidence intervals"
            if inside
            else "At least one score lies outside the chosen model's 95 % confidence intervals"
        )
        lines += [
            f"On this test set {', '.join(better)} scored higher than the chosen {chosen} on "
            f"accuracy or macro-F1. {where}. The choice was not changed after seeing this: "
            "picking the model on test results would be tuning on the test set.",
            "",
        ]
    base = cmp.get("baseline_cnn")
    if base:
        lines += [
            f"Baseline vs transfer learning: the baseline CNN trained from scratch reached "
            f"{pct(base['accuracy'])} accuracy and macro-F1 {num(base['macro_f1'], 3)}; the "
            f"pretrained models ranged from {pct(min(m['accuracy'] for a, m in cmp.items() if a != 'baseline_cnn'))} "
            f"to {pct(max(m['accuracy'] for a, m in cmp.items() if a != 'baseline_cnn'))} accuracy "
            f"(chosen model {pct(t['accuracy'])}).",
            "",
        ]


def section_plane(lines, pv, t) -> None:
    lines += ["## 6. Plane check", ""]
    if pv:
        b = pv["best"]
        lines += [
            "Source: `reports/plane_check_val.json` (scripts/train_plane_check.py).",
            "",
            f"- {pv['arch']} trained on FETAL_PLANES_DB brain planes (+ Roboflow training files) vs "
            f"other planes; best epoch {b['epoch']}; FPDB validation AUC {num(b['fpdb_val_auc'], 4)}.",
            f"- Threshold {num(b['threshold'], 3)} (the highest value that still accepts at least "
            f"{pct(pv['accept_target'], 0)} of the brain images in both validation sources): FPDB "
            f"validation brain accepted {pct(b['fpdb_val_brain_accepted'])}, other planes "
            f"rejected {pct(b['fpdb_val_other_rejected'])}, Roboflow validation pictures accepted "
            f"{pct(b['roboflow_val_accepted'])}.",
            "",
        ]
    pc = (t or {}).get("plane_check")
    if pc:
        e = pc["fetal_planes_db_test"]
        lines += [
            "On the test sets (scripts/evaluate.py):",
            "",
            f"- FETAL_PLANES_DB test patients ({e['patients']}): brain accepted "
            f"{pct(e['brain_accepted'])} of {e['brain_images']}, other planes rejected "
            f"{pct(e['other_rejected'])} of {e['other_images']}, AUC {num(e['auc'], 4)}.",
            f"- Roboflow test pictures accepted: {pct(pc['roboflow_test_accepted'])} "
            f"({pc['roboflow_test_rejected_pictures']:.2f} pictures rejected).",
        ]
        ext = e.get("external_normal_check")
        if ext:
            lines.append(
                f"- External normal check ({ext['images']} images): {ext['what']}. Called normal: "
                f"{pct(ext['called_normal'])}. These come from the same source as the training "
                "normals (other patients), so this checks consistency within that source, not "
                "generalisation to new hospitals."
            )
        lines.append("")
    elif not pv:
        lines += [NOT_YET, ""]


def section_plane_type(lines, ptv, ptt, ptrun) -> None:
    lines += ["### Plane type (added in version 0.2)", ""]
    if not ptv:
        lines += [NOT_YET, ""]
        return
    names = ptv["classes"]
    va = ptv["val_after_temperature"]
    tr, vl = ptv["train_images"], ptv["val_images"]
    lines += [
        "Names the standard axial plane of an accepted scan. Source: `reports/plane_type_val.json` "
        "(scripts/train_plane_type.py).",
        "",
        f"- Data: FETAL_PLANES_DB's own plane labels, with the plane check's patient-level split "
        f"and preprocessing. Train {', '.join(f'{tr[n]} {n.lower()}' for n in names)} "
        f"({ptv['train_patients']} patients); validation "
        f"{', '.join(f'{vl[n]} {n.lower()}' for n in names)} ({ptv['val_patients']} patients). "
        'Brain images labelled "Other" are left out.',
        f"- Model and rule: {ptv['arch']}, three seeds; {ptv['rule']}.",
        "",
        "| Seed | Best epoch | Validation macro-F1 | Validation loss |",
        "|---|---|---|---|",
    ]
    for sd in ptv["seeds"]:
        chosen = " (chosen)" if sd["seed"] == ptv["chosen_seed"] else ""
        lines.append(
            f"| {sd['seed']}{chosen} | {sd['best_epoch']} | {num(sd['val_macro_f1'], 3)} | "
            f"{num(sd['val_loss'], 3)} |"
        )
    lines += [
        "",
        f"- Validation (chosen seed): accuracy {pct(va['accuracy'])}, macro-F1 "
        f"{num(va['macro_f1'], 3)}; recall "
        f"{', '.join(f'{n.lower()} {pct(r)}' for n, r in zip(names, va['per_class']['recall'], strict=True))}.",
        f"- Temperature {num(ptv['temperature'], 2)}, fitted on validation; ECE "
        f"{num(ptv['val_ece_before'], 3)} before and {num(ptv['val_ece_after'], 3)} after. These "
        "were computed on the GPU in mixed precision during training; through the exported "
        "full-precision ONNX model the same validation images give a slightly different ECE "
        "(rerun `scripts/evaluate_plane_type.py --rehearse` to see it).",
        "",
    ]
    if not ptt:
        lines += ["Test: " + NOT_YET, ""]
        return
    when = f", {ptrun['started']}" if ptrun else ""
    total = sum(ptt["images"].values())
    c = ptt["ci95"]
    lines += [
        f"On the held-out FETAL_PLANES_DB test patients (scripts/evaluate_plane_type.py, run once"
        f"{when}; `reports/plane_type_test.json`), through the exported ONNX model:",
        "",
        f"- {ptt['patients']} patients, {total:,} images "
        f"({', '.join(f'{ptt["images"][n]} {n.lower()}' for n in names)}).",
        f"- Accuracy {pct(ptt['accuracy'])} (95 % CI {ci(c['accuracy'])}), macro-F1 "
        f"{num(ptt['macro_f1'], 3)} (95 % CI {ci_score(c['macro_f1'])}), ECE {num(ptt['ece'], 3)}. "
        f"Intervals from {ptt['bootstrap']['resamples']} resamples of whole patients.",
        "",
        "| Plane | Images | Precision | Recall (95 % CI) | F1 |",
        "|---|---|---|---|---|",
    ]
    pc = ptt["per_class"]
    for i, n in enumerate(names):
        lines.append(
            f"| {n} | {ptt['images'][n]} | {pct(pc['precision'][i])} | {pct(pc['recall'][i])} "
            f"({ci(c[f'recall {n}'])}) | {num(pc['f1'][i], 3)} |"
        )
    lines += [
        "",
        "Confusion matrix (rows: true plane, columns: named plane, counts):",
        "",
        "| | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for n, row in zip(names, ptt["confusion"], strict=True):
        lines.append(f"| {n} | " + " | ".join(f"{v:.0f}" for v in row) + " |")
    rf = ptt["roboflow_named_share"]
    lines += [
        "",
        f"Figure: `{ptt['figure']}`.",
        "",
        f"On the {ptt['roboflow_pictures']} Roboflow test pictures, which have no plane labels, it "
        f"names {', '.join(f'{pct(rf[n])} {n.lower()}' for n in names)} (picture-weighted). This "
        "is a description, not an accuracy.",
        "",
    ]


def section_gradcam_latency(lines, t) -> None:
    lines += ["## 7. Grad-CAM check and speed", ""]
    if not t:
        lines += [NOT_YET, ""]
        return
    g = t["gradcam"]
    lat = t["latency_full_pipeline"]
    lines += [
        "Source: `reports/test_metrics.json` (scripts/evaluate.py).",
        "",
        "- Reviewed by eye on 2026-12-20 (not a measurement): in the test grid "
        "(`reports/figures/scans/gradcam_test_grid.png`, two correct and up to two wrong examples "
        "per class), fewer than half of the heatmaps sit on brain structures inside the skull; the "
        "rest sit on the skull edge, the near field under the probe or the area below the head, "
        "also for several correct suggestions. A correct suggestion therefore does not show that "
        "the model used the anomaly itself.",
        f"- Share of CAM energy inside the detected scan area: mean {pct(g['energy_inside_scan_mean'])}, "
        f"minimum {pct(g['energy_inside_scan_min'])}; files with at least 90 % inside: "
        f"{pct(g['files_with_at_least_90_percent_inside'])}. {g['note']}",
        f"- Whole pipeline per scan (decode to heatmap) on this laptop's CPU, ONNX Runtime: median "
        f"{num(lat['threads_4']['median_ms'] / 1000, 2)} s, 95th percentile "
        f"{num(lat['threads_4']['p95_ms'] / 1000, 2)} s with 4 threads; median "
        f"{num(lat['threads_2']['median_ms'] / 1000, 2)} s with 2 threads (more threads do not "
        "help this small model). Target: under 2 s. "
        "A slower laptop will take longer: run benchmark.bat there.",
        "",
    ]


def section_context(lines) -> None:
    lines += [
        "## 8. Context: published results",
        "",
        "Xie et al. (2020, Ultrasound Obstet Gynecol 56:579-587) reported 96.9 % sensitivity and "
        "95.9 % specificity for normal vs abnormal on a large private hospital dataset of axial "
        "fetal brain images. That is **not a like-for-like comparison**: their data is private, "
        "far larger, and labelled differently; ours is a small public collection with heavy "
        "duplication.",
        "",
    ]


def section_problems(lines, data, comparison, selection, t, ptt=None) -> None:
    lines += ["## 9. What did not work well (stated plainly)", ""]
    items = []
    if comparison and selection:
        a = comparison["architectures"][selection["chosen_arch"]]
        why = ""
        if data:
            train = data["totals"]["split"]["train"]["images"]
            counts = [
                c["split"]["train"]["images"] for k, c in data["per_class"].items() if k != "normal"
            ]
            why = (
                f" With {train} training pictures in all, each anomaly class has between "
                f"{min(counts)} and {max(counts)} training pictures."
            )
        items.append(
            f"Validation macro-F1 of the chosen model is {num(a['val_macro_f1_mean'], 3)} ± "
            f"{num(a['val_macro_f1_sd'], 3)}, which is low." + why
        )
    if t:
        unmeasured = [c["display_name"] for c in t["classes"] if not c["measurable"]]
        items.append(
            f"{len(unmeasured)} classes have no test picture ({', '.join(unmeasured)}), so the "
            "model's ability to recognise them is unknown."
        )
        items.append(
            "The test set is small, so the confidence intervals above are wide; a new set of "
            "patients could give quite different numbers."
        )
    if data:
        tot = data["totals"]
        used = sum(v["images"] for v in tot["split"].values())
        items.append(
            "Many files in the public dataset are flipped, stretched or re-coloured copies of the "
            f"same picture: after grouping, {used} distinct pictures remain from {tot['files']:,} "
            f"files ({used / tot['files']:.0%})."
        )
    items += [
        "Normal and abnormal pictures come from different sources (all normals are "
        "FETAL_PLANES_DB images), so the strong normal-vs-abnormal and referral numbers are "
        "probably flattered by source differences; they cannot be taken as screening accuracy.",
        "There are no patient identifiers; cases were reconstructed from file names and image "
        "similarity, so some leakage between splits cannot be ruled out.",
        "The heatmap check only shows that the model looks inside the scan, not that it looks at "
        "the lesion.",
    ]
    if ptt:
        names, cm = ptt["classes"], ptt["confusion"]
        worst = max(
            ((i, j) for i in range(len(names)) for j in range(len(names)) if i != j),
            key=lambda ij: cm[ij[0]][ij[1]] / max(sum(cm[ij[0]]), 1),
        )
        i, j = worst
        rf = ptt["roboflow_named_share"]
        items.append(
            f"The plane-type model's commonest mistake is naming {names[i].lower()} images "
            f"{names[j].lower()} ({cm[i][j] / sum(cm[i]):.0%} of them on test). It was tested on "
            "FETAL_PLANES_DB only; on the study's pictures it almost never names the "
            f"trans-ventricular plane ({pct(rf.get('Trans-ventricular'))}), which cannot be "
            "checked without plane labels."
        )
    lines += [f"- {i}" for i in items] + [""]


def main() -> None:
    data = load("data_summary.json")
    comparison = load("val_comparison.json")
    selection = load("selection.json")
    latency = load("latency_candidates.json")
    cal = load("calibration.json")
    thr = load("referral_threshold.json")
    t = load("test_metrics.json")
    run = load("test_run.json")
    pv = load("plane_check_val.json")
    ptv = load("plane_type_val.json")
    ptt = load("plane_type_test.json")
    ptrun = load("plane_type_test_run.json")

    lines = [
        "# Results",
        "",
        "Generated by `scripts/make_results_md.py` from the JSON files in `reports/`; do not edit "
        "by hand. Each section names the script that produced its numbers. Research prototype for "
        "decision support, not a diagnostic device.",
        "",
    ]
    section_data(lines, data)
    section_validation(lines, comparison, selection, latency)
    section_calibration(lines, cal, thr, data)
    section_test(lines, t, run)
    section_compare(lines, t, comparison, selection)
    section_plane(lines, pv, t)
    section_plane_type(lines, ptv, ptt, ptrun)
    section_gradcam_latency(lines, t)
    section_context(lines)
    section_problems(lines, data, comparison, selection, t, ptt)
    write_text(DOCS_DIR / "results.md", "\n".join(lines))
    print("wrote", DOCS_DIR / "results.md")


if __name__ == "__main__":
    main()
