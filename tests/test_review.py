"""Review sampling never substitutes program output for human judgments."""
from pathlib import Path

import pandas as pd
import pytest

from sms_spam.common import object_hash, read_csv, read_json, write_csv, write_json
from sms_spam.perturb import make_condition
from sms_spam.review import (SOURCE_COLUMNS, prepare_review, summarize_reviews,
                             write_manual_review)


def review_sources():
    return pd.DataFrame({
        "source_id": [f"s{i}" for i in range(8)], "group_id": [f"g{i}" for i in range(8)],
        "label": ["ham"] * 4 + ["spam"] * 4, "y": [0] * 4 + [1] * 4,
        "text": [f"Please meet friends tomorrow number {i}" for i in range(4)]
                + [f"Free cash prize please claim reward {i}" for i in range(4)]})


def review_config():
    return {"split_seeds": [42], "edit_probability": 1.0,
            "evaluation_edit_seed": 31415, "manual_review_per_class": 2}


def prepare_fixture(root):
    frame = review_sources()
    processed = root / "data" / "processed"
    write_csv(frame, processed / "validation_seed_42.csv")
    write_csv(frame.assign(source_id=lambda x: "train_" + x.source_id), processed / "train_seed_42.csv")
    (processed / "test_reserved.csv").write_text("DO NOT READ", encoding="utf-8")


def test_prepare_reviews_cover_both_types_classes_without_test_access(tmp_path, monkeypatch):
    prepare_fixture(tmp_path)
    import sms_spam.data as data
    import sms_spam.review as review
    opened = []

    def guarded_read(path):
        opened.append(Path(path))
        assert "test_reserved" not in str(path)
        return read_csv(path)

    monkeypatch.setattr(data, "read_csv", guarded_read)
    monkeypatch.setattr(review, "read_csv", guarded_read)
    out = prepare_review(tmp_path, review_config())
    manifest = read_json(out / "review_manifest.json")
    assert len(manifest["files"]) == 2
    assert not manifest["test_predictions_computed"]
    for entry in manifest["files"]:
        frame = read_csv(out / entry["path"])
        assert frame.groupby("label").size().to_dict() == {"ham": 2, "spam": 2}
        assert set(frame.condition) == {entry["condition"]}
        assert set(frame.partition) == {"validation"}
        assert set(frame.split_seed) == {42}
        assert set(frame.evaluation_edit_seed) == {31415}
        assert set(frame.edit_probability) == {1.0}
        assert frame.readable_yes_no.eq("").all()
        assert frame.label_preserved_yes_no.eq("").all()
        assert frame.reviewer.eq("").all()
    summary = read_csv(out / "review_summary.csv")
    assert set(summary.condition) == {"substitution", "space"}
    assert (summary.n_complete == 0).all()
    assert (summary.n_passed == 0).all()
    assert (summary.pass_fraction_among_complete == "").all()
    assert (tmp_path / "data/processed/test_reserved.csv").read_text() == "DO NOT READ"
    assert opened


def test_repeat_sampling_preserves_human_answers_and_ignores_stale_files(tmp_path):
    prepare_fixture(tmp_path)
    out = prepare_review(tmp_path, review_config())
    entry = read_json(out / "review_manifest.json")["files"][0]
    path = out / entry["path"]
    frame = read_csv(path)
    frame.loc[0, ["readable_yes_no", "label_preserved_yes_no", "reviewer", "notes"]] = [
        "yes", "yes", "human", "Checked original and edit."]
    write_csv(frame, path)
    expected = path.read_bytes()
    stale = out / "manual_review" / "validation_substitution_deadbeef.csv"
    stale.write_bytes(expected)
    prepare_review(tmp_path, review_config())
    assert path.read_bytes() == expected
    summary = summarize_reviews(out)
    assert summary[summary.label == "all"].n_sampled.sum() == 8
    assert summary[summary.label == "all"].n_passed.sum() == 1
    assert "deadbeef" not in " ".join(summary.review_file)


def test_summary_distinguishes_pass_fail_missing_reviewer_and_invalid(tmp_path):
    edited = make_condition(review_sources(), "space", 1, 31415)
    path = write_manual_review(edited, tmp_path, 2, 42, "space", 31415)
    frame = read_csv(path)
    frame["readable_yes_no"] = [" YES ", "no", "yes", "maybe"]
    frame["label_preserved_yes_no"] = ["是", "yes", "yes", "yes"]
    frame["reviewer"] = ["A", "A", " ", "A"]
    write_csv(frame, path)
    summary = summarize_reviews(tmp_path)
    all_row = summary[summary.label == "all"].iloc[0]
    assert all_row.n_sampled == 4
    assert all_row.n_complete == 2
    assert all_row.n_passed == all_row.n_failed == all_row.n_incomplete == all_row.n_invalid == 1
    assert all_row.n_reviewer_missing == 1
    assert all_row.pass_fraction_among_complete == 0.5
    issues = read_csv(tmp_path / "review_issues.csv")
    assert set(issues.review_status) == {"failed", "incomplete", "invalid"}


def test_legacy_substitution_sample_file_is_reused_byte_for_byte(tmp_path):
    edited = make_condition(review_sources(), "substitution", 1, 31415)
    samples = [edited[(edited.label == label) & edited.changed].sample(n=2, random_state=42)
               for label in ["ham", "spam"]]
    legacy = pd.concat(samples).sort_values(["label", "source_id"])[list(SOURCE_COLUMNS)]
    identity = object_hash(legacy.to_dict(orient="records"))[:12]
    path = tmp_path / "manual_review" / f"validation_substitution_{identity}.csv"
    for col in ["readable_yes_no", "label_preserved_yes_no", "reviewer", "notes"]:
        legacy[col] = ""
    legacy.loc[:, "notes"] = "Legacy notes preserved"
    write_csv(legacy, path)
    expected = path.read_bytes()
    assert write_manual_review(edited, tmp_path, 2, 42, evaluation_seed=31415) == path
    assert path.read_bytes() == expected
    summary = summarize_reviews(tmp_path)
    assert summary[summary.label == "all"].iloc[0].n_sampled == 4


def test_manifest_cannot_summarize_files_outside_manual_review(tmp_path):
    write_json(tmp_path / "review_manifest.json", {"partition": "validation", "files": [
        {"path": "../other.csv", "condition": "substitution"}]})
    with pytest.raises(ValueError, match="directly inside"):
        summarize_reviews(tmp_path)


def test_identical_samples_with_different_provenance_keep_separate_sheets(tmp_path):
    edited = make_condition(review_sources(), "space", 1, 31415)
    first = write_manual_review(edited, tmp_path, 4, 42, "space", 31415)
    original = first.read_bytes()
    second = write_manual_review(edited, tmp_path, 4, 43, "space", 31415)
    assert first != second
    assert first.read_bytes() == original
    assert set(read_csv(second).split_seed) == {43}
    assert write_manual_review(edited, tmp_path, 4, 43, "space", 31415) == second


def test_review_refuses_test_partition_and_unseen_edit(tmp_path):
    frame = make_condition(review_sources(), "substitution", 1, 31415)
    with pytest.raises(ValueError, match="validation"):
        write_manual_review(frame.assign(partition="test"), tmp_path, 2, 42)
    with pytest.raises(ValueError, match="substitution/space"):
        write_manual_review(make_condition(review_sources(), "swap", 1, 31415),
                            tmp_path, 2, 42, "swap")
