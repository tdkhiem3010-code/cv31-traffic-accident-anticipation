"""Download finished Kaggle kernel outputs into artifacts/ and sync web/src/data/benchmarks.json.

Strictly pulls only trained checkpoints, ONNX exports, split.csv, plots, and metric tables
from Notebooks 02, 03, and 04 (never downloads the 1.6 GB video cache or touches test_videos/).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"
CKPTS_DIR = ARTIFACTS / "checkpoints"
ONNX_DIR = ARTIFACTS / "exports" / "onnx"
METRICS_DIR = ARTIFACTS / "metrics"
SPLITS_DIR = ARTIFACTS / "splits"
TMP_DL = ARTIFACTS / "cache" / "kaggle_dl"
WEB_BENCH = PROJECT_ROOT / "web" / "src" / "data" / "benchmarks.json"

for d in (CKPTS_DIR, ONNX_DIR, METRICS_DIR, SPLITS_DIR, TMP_DL):
    d.mkdir(parents=True, exist_ok=True)


def pull_kernel(slug: str, sub: str, force: bool = False) -> Path | None:
    target = TMP_DL / sub
    marker = target / ".pulled_ok"
    if marker.exists() and not force:
        print(f"[{slug}] Already downloaded locally -> skipping ({target})")
        return target
    target.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["kaggle", "kernels", "status", slug],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"[{slug}] {res.stdout.strip()}")
    if "COMPLETE" not in res.stdout.upper():
        return None
    subprocess.run(
        ["kaggle", "kernels", "output", slug, "-p", str(target)],
        check=True,
    )
    marker.write_text("ok", encoding="utf-8")
    return target


def organize_downloads() -> None:
    for p in TMP_DL.rglob("*"):
        if not p.is_file():
            continue
        name = p.name
        if name == "split.csv":
            shutil.copy2(p, SPLITS_DIR / name)
        elif p.suffix == ".pt":
            shutil.copy2(p, CKPTS_DIR / name)
        elif p.suffix == ".onnx":
            shutil.copy2(p, ONNX_DIR / name)
        elif p.suffix in {".csv", ".json", ".png", ".npz"} and not name.startswith("__"):
            # Skip huge per-video raw embeddings from NB04 if any; keep metrics/predictions/plots
            if "features_videomae" in str(p):
                continue
            shutil.copy2(p, METRICS_DIR / name)


def update_web_benchmarks() -> None:
    bench = json.loads(WEB_BENCH.read_text(encoding="utf-8"))

    eda_path = METRICS_DIR / "eda_summary.json"
    if eda_path.exists():
        eda_raw = json.loads(eda_path.read_text(encoding="utf-8"))
        bench["eda"]["total_videos"] = eda_raw["total_videos"]
        bench["eda"]["n_positive"] = eda_raw["n_positive"]
        bench["eda"]["n_negative"] = eda_raw["n_negative"]

    rq1_rows = []
    rq2_rows = []

    rq2_sum_path = METRICS_DIR / "rq2_ablation_summary.csv"
    if rq2_sum_path.exists():
        df2 = pd.read_csv(rq2_sum_path)
        for _, r in df2.iterrows():
            entry = {
                "method": str(r["Method"]),
                "ap_overall_mean": float(r["test_AP_overall_mean"]),
                "ap_overall_std": float(r["test_AP_overall_std"]),
                "map_horizons_mean": float(r["test_mAP_horizons_mean"]),
                "map_horizons_std": float(r["test_mAP_horizons_std"]),
                "ap_05_mean": float(r["test_AP@0.5s_mean"]),
                "ap_10_mean": float(r["test_AP@1.0s_mean"]),
                "ap_15_mean": float(r["test_AP@1.5s_mean"]),
                "ap_20_mean": float(r["test_AP@2.0s_mean"]),
                "mtta_mean": float(r["test_mTTA_mean"]),
                "mtta_std": float(r["test_mTTA_std"]),
                "tta_r80_mean": float(r["test_TTA@R80_mean"]),
                "fpr_r80_mean": float(r["test_FPR@R80_mean"]),
            }
            rq2_rows.append(entry)

            if "Baseline 1" in entry["method"]:
                rq1_rows.append(
                    {
                        "method": "Baseline 1: CNN-LSTM (ConvNeXt-Tiny + BCE)",
                        "backbone": "ConvNeXt-Tiny",
                        "ap_overall": entry["ap_overall_mean"],
                        "map_horizons": entry["map_horizons_mean"],
                        "ap_05": entry["ap_05_mean"],
                        "ap_10": entry["ap_10_mean"],
                        "ap_15": entry["ap_15_mean"],
                        "ap_20": entry["ap_20_mean"],
                        "mtta": entry["mtta_mean"],
                        "tta_r80": entry["tta_r80_mean"],
                        "fpr_r80": entry["fpr_r80_mean"],
                    }
                )

    for tsm_file in sorted(METRICS_DIR.glob("metrics_tsm_*.json")):
        d = json.loads(tsm_file.read_text(encoding="utf-8"))
        tm = d["test_metrics"]
        rq1_rows.append(
            {
                "method": d["method"],
                "backbone": "ResNet34-TSM",
                "ap_overall": float(tm["AP_overall"]),
                "map_horizons": float(tm["mAP_horizons"]),
                "ap_05": float(tm["AP@0.5s"]),
                "ap_10": float(tm["AP@1.0s"]),
                "ap_15": float(tm["AP@1.5s"]),
                "ap_20": float(tm["AP@2.0s"]),
                "mtta": float(tm["mTTA"]),
                "tta_r80": float(tm["TTA@R80"]),
                "fpr_r80": float(tm["FPR@R80"]),
            }
        )

    vmae_path = METRICS_DIR / "videomae_results_all_runs.csv"
    if vmae_path.exists():
        vdf = pd.read_csv(vmae_path)
        for name, grp in vdf.groupby("exp_name"):
            rq1_rows.append(
                {
                    "method": str(name),
                    "backbone": "VideoMAE-base",
                    "ap_overall": float(grp["test_AP_overall"].mean()),
                    "map_horizons": float(grp["test_mAP_horizons"].mean()),
                    "ap_05": float(grp["test_AP@0.5s"].mean()),
                    "ap_10": float(grp["test_AP@1.0s"].mean()),
                    "ap_15": float(grp["test_AP@1.5s"].mean()),
                    "ap_20": float(grp["test_AP@2.0s"].mean()),
                    "mtta": float(grp["test_mTTA"].mean()),
                    "tta_r80": float(grp["test_TTA@R80"].mean()),
                    "fpr_r80": float(grp["test_FPR@R80"].mean()),
                }
            )

    # Also add best proposed RQ2 row to RQ1 comparison table for side-by-side overview
    if rq2_rows:
        best_rq2 = max(rq2_rows, key=lambda x: 0.5 * x["ap_overall_mean"] + 0.5 * x["map_horizons_mean"])
        if "Baseline 1" not in best_rq2["method"]:
            rq1_rows.append(
                {
                    "method": f"Proposed (RQ2 Best): {best_rq2['method']}",
                    "backbone": "ConvNeXt-Tiny",
                    "ap_overall": best_rq2["ap_overall_mean"],
                    "map_horizons": best_rq2["map_horizons_mean"],
                    "ap_05": best_rq2["ap_05_mean"],
                    "ap_10": best_rq2["ap_10_mean"],
                    "ap_15": best_rq2["ap_15_mean"],
                    "ap_20": best_rq2["ap_20_mean"],
                    "mtta": best_rq2["mtta_mean"],
                    "tta_r80": best_rq2["tta_r80_mean"],
                    "fpr_r80": best_rq2["fpr_r80_mean"],
                }
            )

    bench["rq1_baselines"] = rq1_rows
    bench["rq2_ablation"] = rq2_rows
    bench["status"] = "ready" if (len(rq1_rows) >= 3 and len(rq2_rows) >= 6) else "partial"
    WEB_BENCH.write_text(json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated {WEB_BENCH} (rq1={len(rq1_rows)} rows, rq2={len(rq2_rows)} rows, status={bench['status']})")


def main() -> None:
    pull_kernel("khiemtran3010/cv31-02-cnnlstm-rq2-ablation", "nb02")
    pull_kernel("khiemtran3010/cv31-03-baseline-tsm", "nb03")
    pull_kernel("khiemtran3010/cv31-04-baseline-videomae", "nb04")
    organize_downloads()
    update_web_benchmarks()


if __name__ == "__main__":
    main()
