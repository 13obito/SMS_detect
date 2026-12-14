"""Saved-results export keeps units, undefined values and source provenance intact."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sms_spam.common import file_hash, read_json, write_csv, write_json
from sms_spam.final_report import export_final_report


def saved_run(root: Path, seeds=(42, 43), ap=True, low_fpr=True, partitions=True):
    run = root / "results" / "fixture"
    final = run / "final_test"
    final.mkdir(parents=True)
    rows, models = [], []
    for model in ["word_baseline", "character_baseline"]:
        for seed in seeds:
            models.append({"seed": seed, "model": model, "representation": model.split("_")[0],
                           "augmentation": False, "C": 1.0, "threshold": 0.3,
                           "low_fpr_threshold": 0.6 if low_fpr else None,
                           "n_training_sources": 90, "n_validation_sources": 20})
            for operating in ["selected_f1", *(["low_fpr"] if low_fpr else [])]:
                for condition in ["clean", "substitution_p0.2"]:
                    row = {"model": model, "seed": seed, "condition": condition, "operating_point": operating,
                           "spam_precision": 0.9, "spam_recall": 0.8 if seed == 42 else 0.6,
                           "spam_f1": 0.8, "ham_fpr": 0.01, "n_messages": 15}
                    if ap:
                        row["spam_ap"] = 0.85
                    rows.append(row)
    scores = pd.DataFrame(rows)
    keys = ["model", "condition", "operating_point"]
    metrics = ["spam_precision", "spam_recall", "spam_f1", "ham_fpr", *(["spam_ap"] if ap else [])]
    summary = scores.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    write_csv(summary.reset_index(), final / "test_mean_std.csv")
    write_csv(scores, final / "test_metrics_by_seed.csv")
    write_csv(pd.DataFrame([{"model": "word_baseline", "condition": "substitution_p0.2",
                             "operating_point": "selected_f1", "f1_drop_pp_mean": 7.5,
                             "f1_drop_pp_std": 0.4}]), final / "test_robustness_changes_mean_std.csv")
    write_csv(pd.DataFrame([{"candidate": "character_baseline", "reference": "word_baseline",
                             "condition": "substitution_p0.2", "metric": "spam_f1",
                             "difference_pp": 4.25, "ci95_low_pp": 1.5, "ci95_high_pp": 7.0}]),
              final / "paired_bootstrap_contrasts.csv")
    # Literal SMS text must not be interpreted as a missing spreadsheet value.
    write_csv(pd.DataFrame([{"source_id": "sms_1", "original_text": "NA", "text": "NA"}]),
              final / "cross_model_examples.csv")
    frozen = {"models": models, "config": {"word_ngram_range": [1, 2], "low_fpr_target": 0.01}}
    if partitions:
        frozen["data_partitions"] = [{"seed": seed, "partition": partition, "total_messages": n,
                                       "spam": spam, "ham": n - spam}
                                      for seed in seeds for partition, n, spam in
                                      [("train", 90, 10), ("validation", 20, 4), ("test", 15, 3)]]
    write_json(run / "frozen_manifest.json", frozen)
    write_json(final / "run_manifest.json", {
        "n_test_sources": 15, "created_at_utc": "2026-12-04T00:00:00+00:00",
        "frozen_manifest_sha256": file_hash(run / "frozen_manifest.json"),
        "artifact_sha256": {path.name: file_hash(path) for path in final.glob("*.csv")},
    })
    return final


def test_export_saved_results_preserves_units_and_never_needs_model_or_raw_data(tmp_path, monkeypatch):
    final = saved_run(tmp_path)
    import joblib
    monkeypatch.setattr(joblib, "load", lambda *_a, **_k: pytest.fail("Exporter attempted to load a model"))
    out = export_final_report(tmp_path, "fixture")
    primary = pd.read_csv(out / "table3_test_results_percent.csv")
    assert np.allclose(primary.spam_recall_mean_percent, 70)
    assert np.allclose(primary.spam_recall_std_pp, np.std([80, 60], ddof=1))
    assert np.allclose(primary.ham_fpr_mean_percent, 1)
    assert np.allclose(primary.spam_ap_mean_percent, 85)
    assert (primary.n_fitted_seeds == 2).all()
    assert (primary.operating_point == "selected_f1").all()
    low = pd.read_csv(out / "table4_low_fpr_results_percent.csv")
    assert (low.operating_point == "low_fpr").all()
    assert pd.read_csv(out / "table5_robustness_changes_pp.csv").f1_drop_pp_mean.iat[0] == 7.5
    contrast = pd.read_csv(out / "table6_paired_contrasts_pp.csv").iloc[0]
    assert contrast.difference_pp == 4.25 and contrast.ci95_low_pp == 1.5
    assert (out / "cross_model_examples.csv").read_bytes() == (final / "cross_model_examples.csv").read_bytes()
    assert len(pd.read_csv(out / "table1_data_partitions.csv")) == 6
    assert (out / "figures/recall_fpr_selected_f1.png").stat().st_size > 1000
    assert (out / "figures/recall_fpr_low_fpr.svg").exists()
    manifest = read_json(out / "export_manifest.json")
    assert not manifest["raw_test_messages_read"] and not manifest["models_loaded"]
    assert manifest["ap_available"]
    assert manifest["source_sha256"]["final_test/test_mean_std.csv"] == file_hash(final / "test_mean_std.csv")
    assert not (tmp_path / "data").exists()  # No dataset is required or created.


def test_single_seed_old_artifacts_keep_sd_missing_and_do_not_invent_ap(tmp_path):
    saved_run(tmp_path, seeds=(42,), ap=False, low_fpr=False, partitions=False)
    out = export_final_report(tmp_path, "fixture")
    primary = pd.read_csv(out / "table3_test_results_percent.csv")
    assert primary.spam_recall_std_pp.isna().all()
    assert not any("spam_ap" in column for column in primary)
    assert not (out / "table4_low_fpr_results_percent.csv").exists()
    assert not (out / "figures/recall_fpr_low_fpr.png").exists()
    partition = pd.read_csv(out / "table1_data_partitions.csv")
    assert set(partition.total_messages) == {90, 20, 15}
    assert "spam" not in partition  # Missing class counts cannot be inferred.
    assert "AP is absent" in (out / "report_notes.txt").read_text(encoding="utf-8")


def test_modified_final_artifact_is_rejected_before_export(tmp_path):
    final = saved_run(tmp_path)
    target = final / "test_mean_std.csv"
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="artifact changed"):
        export_final_report(tmp_path, "fixture")
    assert not (final / "report").exists()


@pytest.mark.parametrize("run", ["../fixture", "fixture/test", "", "C:\\fixture"])
def test_report_rejects_path_traversal(tmp_path, run):
    with pytest.raises(ValueError, match="Run name"):
        export_final_report(tmp_path, run)


def test_export_requires_completed_saved_final_evaluation(tmp_path):
    with pytest.raises(FileNotFoundError, match="Saved final evaluation is incomplete"):
        export_final_report(tmp_path, "fixture")
