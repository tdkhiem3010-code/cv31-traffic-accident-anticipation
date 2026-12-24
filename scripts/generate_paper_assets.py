"""Generate IEEE Overleaf LaTeX tables, 300-DPI figures, and Vercel demo cases from REAL Kaggle results.

Reads only verified outputs in `artifacts/metrics/` and `artifacts/splits/split.csv`.
NEVER fabricates any numbers and NEVER touches `test_videos/` directly (only reads
`external_test_results.json` if Step 6 has already been executed).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"
SPLITS_DIR = PROJECT_ROOT / "artifacts" / "splits"
TABLES_DIR = PROJECT_ROOT / "report" / "paper" / "tables"
FIGS_DIR = PROJECT_ROOT / "report" / "paper" / "figures"
WEB_BENCH = PROJECT_ROOT / "web" / "src" / "data" / "benchmarks.json"
WEB_DEMOS = PROJECT_ROOT / "web" / "src" / "data" / "demo_cases.json"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def build_rq2_latex_table() -> None:
    p = METRICS_DIR / "rq2_ablation_summary.csv"
    if not p.exists():
        print("Skip RQ2 table (rq2_ablation_summary.csv not found yet).")
        return
    df = pd.read_csv(p)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Controlled RQ2 ablation on the fixed Nexar Test split ($N=225$, mean $\pm$ SD across 3 seeds). All variants share the exact same ConvNeXt-Tiny features, \texttt{split.csv}, and causal protocol.}",
        r"\label{tab:rq2_ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Configuration & AP Overall (\%) & mAP$_{4H}$ (\%) & AP@0.5s & AP@1.0s & AP@1.5s & AP@2.0s & mTTA (s) \\",
        r"\midrule",
    ]
    best_ap = df["test_AP_overall_mean"].max()
    best_mtta = df["test_mTTA_mean"].max()
    for _, r in df.iterrows():
        m = tex_escape(str(r["Method"]))
        ap_s = f"{r['test_AP_overall_mean']*100:.2f} $\\pm$ {r['test_AP_overall_std']*100:.2f}"
        if abs(r["test_AP_overall_mean"] - best_ap) < 1e-6:
            ap_s = r"\textbf{" + ap_s + "}"
        mtta_s = f"{r['test_mTTA_mean']:.3f} $\\pm$ {r['test_mTTA_std']:.3f}"
        if abs(r["test_mTTA_mean"] - best_mtta) < 1e-6:
            mtta_s = r"\textbf{" + mtta_s + "}"
        lines.append(
            f"{m} & {ap_s} & {r['test_mAP_horizons_mean']*100:.2f} $\\pm$ {r['test_mAP_horizons_std']*100:.2f} & "
            f"{r['test_AP@0.5s_mean']*100:.2f} & {r['test_AP@1.0s_mean']*100:.2f} & "
            f"{r['test_AP@1.5s_mean']*100:.2f} & {r['test_AP@2.0s_mean']*100:.2f} & {mtta_s} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (TABLES_DIR / "table_rq2_ablation.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote table_rq2_ablation.tex")


def build_rq1_latex_table_and_figure() -> None:
    if not WEB_BENCH.exists():
        return
    bench = json.loads(WEB_BENCH.read_text(encoding="utf-8"))
    rq1 = bench.get("rq1_baselines", [])
    if not rq1:
        print("Skip RQ1 table (no baseline rows yet).")
        return

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{RQ1 main benchmark comparison across temporal architectures on the Nexar Test split ($N=225$, strictly pre-event causal evaluation).}",
        r"\label{tab:rq1_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Model & AP Overall (\%) & mAP$_{4H}$ (\%) & AP@0.5s & AP@1.0s & AP@1.5s & AP@2.0s & mTTA (s) & FPR@R80 (\%) \\",
        r"\midrule",
    ]
    for r in rq1:
        lines.append(
            f"{tex_escape(r['method'])} & {r['ap_overall']*100:.2f} & {r['map_horizons']*100:.2f} & "
            f"{r['ap_05']*100:.2f} & {r['ap_10']*100:.2f} & {r['ap_15']*100:.2f} & {r['ap_20']*100:.2f} & "
            f"{r['mtta']:.3f} & {r['fpr_r80']*100:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (TABLES_DIR / "table_rq1_baselines.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote table_rq1_baselines.tex")

    # 300-DPI Multi-horizon AP comparison plot
    horizons = [0.5, 1.0, 1.5, 2.0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=300)
    for r in rq1:
        ys = [r["ap_05"] * 100, r["ap_10"] * 100, r["ap_15"] * 100, r["ap_20"] * 100]
        axes[0].plot(horizons, ys, marker="o", linewidth=2.2, label=r["method"])
    axes[0].set_title("Multi-Horizon AP Decay Across Architectures (Nexar Test)")
    axes[0].set_xlabel("Prediction Horizon Before Collision (s)")
    axes[0].set_ylabel("Average Precision (%)")
    axes[0].set_xticks(horizons)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    for r in rq1:
        axes[1].scatter(r["fpr_r80"] * 100, r["mtta"], s=110, label=r["method"])
        lbl = r["method"].replace("Baseline 1: ", "").replace(" (Baseline 3)", "")
        dx, ha = (-8, "right") if r["fpr_r80"] * 100 > 48 else (8, "left")
        axes[1].annotate(
            lbl,
            (r["fpr_r80"] * 100, r["mtta"]),
            textcoords="offset points",
            xytext=(dx, 5),
            ha=ha,
            fontsize=8,
        )
    axes[1].set_xlim(31, 59)
    axes[1].set_title("Earliness vs. False Alarm Trade-off (mTTA vs. FPR@R80)")
    axes[1].set_xlabel("False Positive Rate at 80% Recall (%) — Lower is Better")
    axes[1].set_ylabel("Mean Time-to-Accident mTTA (s) — Higher is Better")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGS_DIR / "fig_rq1_horizons_and_tradeoff.png", bbox_inches="tight")
    plt.close(fig)
    print("Wrote fig_rq1_horizons_and_tradeoff.png")


def build_external_test_latex_table() -> None:
    p = METRICS_DIR / "external_test_results.json"
    if not p.exists():
        print("Skip external test table (external_test_results.json not found yet).")
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    models = data.get("models", [])
    if not models:
        return

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-domain frozen evaluation on the 13 sealed external dashcam videos (8 accidents, 5 normal driving) and real-time latency benchmark on an NVIDIA GeForce RTX 2060 (6~GB).}",
        r"\label{tab:external_test}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Model / System & AP (\%) & AUC (\%) & Acc (\%) & Recall (\%) & FPR (\%) & F1 (\%) & Latency (ms/f) & Speed (FPS) \\",
        r"\midrule",
    ]
    for m in models:
        lines.append(
            f"{tex_escape(m['model_label'])} & {m['AP']*100:.1f} & {m['ROC_AUC']*100:.1f} & "
            f"{m['Accuracy']*100:.1f} & {m['Recall']*100:.1f} & {m['FPR']*100:.1f} & {m['F1']*100:.1f} & "
            f"{m['mean_ms_per_frame']:.1f} & {m['mean_effective_fps']:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (TABLES_DIR / "table_external_test.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote table_external_test.tex")


def build_vercel_demo_cases() -> None:
    """Export 4 representative Nexar test-video risk trajectories for offline Vercel interactive demo."""
    split_p = SPLITS_DIR / "split.csv"
    base_npz = METRICS_DIR / "test_predictions_baseline_cnnlstm.npz"
    prop_npz = METRICS_DIR / "test_predictions_best_rq2.npz"
    if not (split_p.exists() and base_npz.exists() and prop_npz.exists()):
        print("Skip demo_cases.json (waiting for Notebook 02 prediction archives).")
        return

    split_df = pd.read_csv(split_p, dtype={"video_id": str})
    test_df = split_df[split_df["split"] == "test"].copy()
    base = np.load(base_npz)
    prop = np.load(prop_npz)

    pos_scores = []
    neg_scores = []
    for _, row in test_df.iterrows():
        vid = str(row["video_id"])
        if f"{vid}__prob" not in prop:
            continue
        p_prop = prop[f"{vid}__prob"]
        ts = prop[f"{vid}__ts"]
        peak = float(np.max(p_prop))
        if int(row["target"]) == 1:
            pos_scores.append((peak, vid, float(row["time_of_event"]), float(row["time_of_alert"]), ts))
        else:
            neg_scores.append((peak, vid, ts))

    pos_scores.sort(key=lambda x: x[0], reverse=True)
    neg_scores.sort(key=lambda x: x[0])

    selected = []
    if pos_scores:
        # 1. Strong early-warning True Positive
        selected.append(("true_positive_early", "Cảnh báo sớm chính xác (Va chạm)", 1, pos_scores[min(3, len(pos_scores) - 1)]))
        # 2. Challenging / borderline collision (hard case)
        selected.append(("hard_case_positive", "Ca khó / tín hiệu muộn (Va chạm)", 1, pos_scores[len(pos_scores) // 2]))
    if neg_scores:
        # 3. Clean True Negative normal driving
        selected.append(("true_negative_safe", "Lái xe bình thường (An toàn)", 0, neg_scores[min(5, len(neg_scores) - 1)]))
        # 4. Challenging hard-negative (near-miss / false-alarm risk)
        selected.append(("hard_negative_near_alarm", "Ca bình thường dễ gây báo động giả", 0, neg_scores[-2 if len(neg_scores) > 1 else -1]))

    cases = []
    for key, title, target, info in selected:
        vid = info[1]
        ts = prop[f"{vid}__ts"].astype(float)
        p_prop = prop[f"{vid}__prob"].astype(float)
        p_base = base[f"{vid}__prob"].astype(float)
        cases.append(
            {
                "case_id": key,
                "title": title,
                "video_id": vid,
                "target": target,
                "time_of_event": round(info[2], 3) if target == 1 else None,
                "time_of_alert": round(info[3], 3) if target == 1 and not np.isnan(info[3]) else None,
                "timestamps": [round(x, 2) for x in ts.tolist()],
                "proposed_probs": [round(x, 4) for x in p_prop.tolist()],
                "baseline_probs": [round(x, 4) for x in p_base.tolist()],
            }
        )

    WEB_DEMOS.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(cases)} representative Nexar test trajectories -> {WEB_DEMOS}")


def main() -> None:
    build_rq2_latex_table()
    build_rq1_latex_table_and_figure()
    build_external_test_latex_table()
    build_vercel_demo_cases()


if __name__ == "__main__":
    main()
