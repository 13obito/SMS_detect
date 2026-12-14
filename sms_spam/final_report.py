"""Create report tables and figures from saved evaluation artifacts only.

This module never loads a fitted model or the reserved raw test messages. Re-running
the exporter changes presentation, not predictions, thresholds, or model selection.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import file_hash, read_json, write_csv, write_json


REPORT_METRICS = ("spam_precision", "spam_recall", "spam_f1", "ham_fpr", "spam_ap")


def _read_table(path: Path) -> pd.DataFrame:
    # These are numerical tables. Empty sample SDs must remain missing, not zero.
    return pd.read_csv(path, encoding="utf-8-sig")


def _percent_table(summary: pd.DataFrame, scores: pd.DataFrame, operating: str) -> pd.DataFrame:
    subset = summary[summary.operating_point == operating].copy()
    keys = ["model", "condition", "operating_point"]
    columns = [*keys]
    renames = {}
    for metric in REPORT_METRICS:
        for statistic, suffix in [("mean", "mean_percent"), ("std", "std_pp")]:
            name = f"{metric}_{statistic}"
            if name in subset:
                subset[name] = pd.to_numeric(subset[name], errors="raise") * 100
                columns.append(name)
                renames[name] = f"{metric}_{suffix}"
    result = subset[columns].rename(columns=renames)
    counts = scores.groupby(keys, dropna=False).agg(n_fitted_seeds=("seed", "nunique")).reset_index()
    return result.merge(counts, on=keys, validate="1:1")


def _partition_table(frozen: dict, final_manifest: dict) -> pd.DataFrame:
    if frozen.get("data_partitions"):
        return pd.DataFrame(frozen["data_partitions"])
    # Older frozen runs recorded source counts per fitted model, not all class counts.
    sizes = {}
    for item in frozen["models"]:
        for partition, key in [("train", "n_training_sources"), ("validation", "n_validation_sources")]:
            if key not in item:
                continue
            index = (item["seed"], partition)
            if index in sizes and sizes[index] != item[key]:
                raise ValueError("Inconsistent saved source counts across models for the same split.")
            sizes[index] = item[key]
    for seed in sorted({item["seed"] for item in frozen["models"]}):
        sizes[(seed, "test")] = final_manifest["n_test_sources"]
    return pd.DataFrame([{"seed": seed, "partition": partition, "total_messages": n}
                         for (seed, partition), n in sorted(sizes.items())])


def _recall_fpr_figure(summary: pd.DataFrame, operating: str, out: Path,
                       run_name: str, final_manifest: dict, n_seeds: int) -> list[Path]:
    subset = summary[summary.operating_point == operating]
    if subset.empty:
        return []
    conditions = list(dict.fromkeys(subset.condition))
    models = list(dict.fromkeys(subset.model))
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4.8, len(conditions) * 0.65 + 2.5)))
    offsets = np.linspace(-0.27, 0.27, len(models)) if len(models) > 1 else [0.0]
    for ax, metric, label in zip(axes, ["spam_recall", "ham_fpr"], ["Spam recall", "Ham false-positive rate"]):
        for offset, model in zip(offsets, models):
            rows = subset[subset.model == model].set_index("condition").reindex(conditions)
            mean = rows[f"{metric}_mean"].to_numpy(dtype=float) * 100
            sd_column = f"{metric}_std"
            sd = rows[sd_column].to_numpy(dtype=float) * 100 if sd_column in rows else np.full(len(rows), np.nan)
            positions = np.arange(len(conditions)) + offset
            points = ax.plot(mean, positions, "o", label=model, markersize=4)[0]
            finite = np.isfinite(mean) & np.isfinite(sd)
            if finite.any():
                ax.errorbar(mean[finite], positions[finite], xerr=sd[finite], fmt="none",
                            color=points.get_color(), capsize=2, linewidth=1)
        ax.set(yticks=np.arange(len(conditions)), yticklabels=conditions,
               xlabel=f"{label} (%)", ylabel="Evaluation condition", title=label)
        # Avoid meaningless negative rates or recall >100 from autoscaling a
        # constant perfect-score fixture. Still show full SD whiskers if they
        # extend beyond the probability bounds on a nonconstant evaluation.
        means = subset[f"{metric}_mean"].to_numpy(dtype=float) * 100
        spread = subset[f"{metric}_std"].fillna(0).to_numpy(dtype=float) * 100
        valid = np.isfinite(means) & np.isfinite(spread)
        if valid.any():
            low = min(0.0, float(np.min(means[valid] - spread[valid])) * 1.1)
            upper = float(np.max(means[valid] + spread[valid]))
            high = max(100.0, upper) if metric == "spam_recall" else max(1.0, upper * 1.1)
            ax.set_xlim(low, high)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Frozen test recall and false positives ({operating})", fontsize=13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.09), ncol=2,
               frameon=False, fontsize=9)
    date = final_manifest.get("created_at_utc", "not recorded")
    fig.text(0.5, 0.025,
             f"Source: {run_name}/final_test/test_mean_std.csv; test sources n={final_manifest['n_test_sources']}; "
             f"{n_seeds} fitted split seed(s).\n"
             f"Points: mean; whiskers: sample SD (ddof=1), omitted when undefined. Shared test set. Run UTC: {date}",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.22, 1, 0.94))
    paths = [out / "figures" / f"recall_fpr_{operating}.{extension}" for extension in ["png", "svg"]]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return paths


def export_final_report(root: Path, frozen_name: str) -> Path:
    """Export final_test/report using only saved results; return that directory.

    Metric means are percentages, standard deviations and contrasts are percentage
    points. The exporter preserves missing AP and undefined one-seed SD. Existing
    artifact hashes, when recorded by the evaluation, are checked before export.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", frozen_name or ""):
        raise ValueError("Run name must contain only letters, digits, underscores and hyphens.")
    run = Path(root) / "results" / frozen_name
    final = run / "final_test"
    required = [run / "frozen_manifest.json", final / "run_manifest.json",
                final / "test_mean_std.csv", final / "test_metrics_by_seed.csv",
                final / "test_robustness_changes_mean_std.csv", final / "paired_bootstrap_contrasts.csv"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Saved final evaluation is incomplete: " + ", ".join(missing))
    frozen, final_manifest = read_json(required[0]), read_json(required[1])
    frozen_hash = final_manifest.get("frozen_manifest_sha256")
    if frozen_hash and frozen_hash != file_hash(required[0]):
        raise ValueError("Frozen manifest differs from the one used for the saved final evaluation.")
    for filename, expected in final_manifest.get("artifact_sha256", {}).items():
        if Path(filename).name != filename or filename in {".", ".."}:
            raise ValueError("Invalid saved artifact path in final manifest.")
        path = final / filename
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Saved final artifact changed or is missing: {filename}")
    summary, scores = _read_table(required[2]), _read_table(required[3])
    keys = ["model", "condition", "operating_point"]
    if summary.duplicated(keys).any() or scores.duplicated([*keys, "seed"]).any():
        raise ValueError("Saved metrics contain duplicate model/condition/operating-point/seed rows.")
    if not (summary.operating_point == "selected_f1").any():
        raise ValueError("Saved results contain no primary selected_f1 evaluation.")
    if len(summary.merge(scores[keys].drop_duplicates(), on=keys, how="outer", indicator=True)
           .query('_merge != "both"')):
        raise ValueError("Saved summaries and seed-level metrics have different evaluation keys.")
    out = final / "report"
    out.mkdir(exist_ok=True)
    created = []

    def table(frame, name):
        path = out / name
        write_csv(frame, path)
        created.append(path)

    table(_partition_table(frozen, final_manifest), "table1_data_partitions.csv")
    setting_columns = ["seed", "model", "representation", "augmentation", "C", "threshold", "low_fpr_threshold",
                       "n_training_sources", "n_training_rows", "training_weight_sum", "n_validation_sources",
                       "n_validation_variant_rows", "vocabulary_size"]
    settings = pd.DataFrame(frozen["models"])
    table(settings[[c for c in setting_columns if c in settings]], "table2_model_settings.csv")
    table(pd.DataFrame([{"setting": key, "value": json.dumps(value, ensure_ascii=False)}
                        for key, value in frozen.get("config", {}).items()], columns=["setting", "value"]),
          "table2_shared_settings.csv")
    table(_percent_table(summary, scores, "selected_f1"), "table3_test_results_percent.csv")
    if (summary.operating_point == "low_fpr").any():
        table(_percent_table(summary, scores, "low_fpr"), "table4_low_fpr_results_percent.csv")
    table(_read_table(required[4]), "table5_robustness_changes_pp.csv")
    table(_read_table(required[5]), "table6_paired_contrasts_pp.csv")
    optional_inputs = []
    for name in ["cross_model_counts.csv", "cross_model_examples.csv"]:
        source = final / name
        if source.is_file():
            # Preserve literal SMS values such as 'NA' and empty human annotation fields.
            shutil.copyfile(source, out / name)
            optional_inputs.append(source)
            created.append(out / name)
    n_seeds = int(scores.seed.nunique())
    for operating in ["selected_f1", "low_fpr"]:
        created.extend(_recall_fpr_figure(summary, operating, out, frozen_name, final_manifest, n_seeds))
    fpr_target = frozen.get("config", {}).get("low_fpr_target")
    target_label = f"{100 * fpr_target:g}% " if fpr_target is not None else ""
    notes = [
        "FINAL REPORT ARTIFACT GUIDE",
        "These artifacts describe a saved frozen test evaluation. Export does not train models, read raw test messages, or choose settings.",
        "table3/table4: *_mean_percent values are percentages; *_std_pp are sample standard deviations in percentage points (ddof=1).",
        "Blank SD is undefined (including single-seed runs); it is never replaced by zero. Blank metrics remain undefined.",
        "table5/table6 already use percentage points and are copied without additional scaling. F1 drop = clean F1 - edited F1.",
        "For candidate-reference contrasts, positive F1/precision/recall is higher; negative ham FPR or F1 drop is lower.",
        "All fitted seeds share the same test messages. Seed SD is not a confidence interval and does not represent independent test datasets.",
        "Paired bootstrap intervals are conditional on frozen fits; see bootstrap_unit and the final run manifest for interpretation.",
        f"The optional {target_label}clean-validation ham FPR target is not a guarantee for test FPR.",
        "Existing final_test/figures/final_robustness.png and .svg contain the original F1 comparison.",
        "Cross-model category counts may overlap. Cases preserve seed and operating point and are illustrative, not a random sample.",
    ]
    if "spam_ap_mean" not in summary:
        notes.append("AP is absent from this older saved run; no AP columns or values have been fabricated.")
    else:
        notes.append("AP uses saved probability-based average precision; no-positive subsets are undefined. AP is not trapezoidal PR-AUC.")
    if not frozen.get("data_partitions"):
        notes.append("Original class/group partition counts were not frozen; table1 reports only source counts available in saved manifests.")
    notes_path = out / "report_notes.txt"
    notes_path.write_text("\n\n".join(notes) + "\n", encoding="utf-8")
    created.append(notes_path)
    write_json(out / "export_manifest.json", {
        "frozen_run": frozen_name, "source_evaluation_created_at_utc": final_manifest.get("created_at_utc"),
        "n_test_sources": final_manifest["n_test_sources"], "n_fitted_seeds": n_seeds,
        "source_sha256": {str(path.relative_to(run)).replace("\\", "/"): file_hash(path)
                          for path in [*required, *optional_inputs]},
        "output_sha256": {str(path.relative_to(out)).replace("\\", "/"): file_hash(path) for path in created},
        "ap_available": "spam_ap_mean" in summary, "raw_test_messages_read": False,
        "models_loaded": False, "models_trained": False,
    })
    return out
