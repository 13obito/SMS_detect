"""Hand-constructed outcomes test the pairing and interpretation of case reports."""
from __future__ import annotations

import pandas as pd
import pytest

from sms_spam.analysis import cross_model_cases
from sms_spam.common import read_json


def case_predictions():
    rows = []
    # a: edit failure repaired; b: baseline already missed clean, repaired edited;
    # c: new ham FP; d: both models wrong. Two seeds/op points must stay separate.
    labels = [1, 1, 0, 0]
    for seed in [42, 43]:
        for operating in ["selected_f1", "low_fpr"]:
            for model in ["word_baseline", "character_baseline"]:
                for condition in ["clean", "substitution_p0.2", "space_p0.3"]:
                    guesses = ([1, 0, 0, 1] if condition == "clean" else
                               [0, 0, 0, 1] if model == "word_baseline" else [1, 1, 1, 1])
                    # A different second seed/op result detects accidental pooling.
                    if seed == 43 and operating == "low_fpr" and model == "character_baseline":
                        guesses = [1, 0, 0, 1] if condition == "clean" else [0, 0, 0, 1]
                    for source_id, y, predicted in zip("abcd", labels, guesses):
                        original = f"original message {source_id}"
                        edited = original if condition == "clean" else f"edited message {source_id}"
                        rows.append({"seed": seed, "operating_point": operating, "model": model,
                                     "condition": condition, "source_id": source_id, "group_id": source_id,
                                     "label": "spam" if y else "ham", "y": y,
                                     "original_text": original, "text": edited,
                                     "changed": condition != "clean", "predicted_y": predicted,
                                     "spam_probability": 0.8 if predicted else 0.2, "threshold": 0.5})
    return pd.DataFrame(rows)


def test_known_counts_keep_seeds_conditions_and_operating_points_separate(tmp_path):
    result = cross_model_cases(case_predictions(), tmp_path, examples_per_category=1)
    counts = result["counts"]
    selected = counts[(counts.seed == 42) & (counts.condition == "substitution_p0.2")
                      & (counts.operating_point == "selected_f1")].set_index("category")
    assert selected.n_cases.to_dict() == {"recovered_spam": 2, "new_ham_false_positive": 1,
                                         "both_wrong": 1, "perturbation_recovery": 1}
    assert selected.n_eligible.to_dict() == {"recovered_spam": 2, "new_ham_false_positive": 1,
                                            "both_wrong": 4, "perturbation_recovery": 1}
    assert selected.loc["both_wrong", "fraction_of_eligible"] == 0.25
    second = counts[(counts.seed == 43) & (counts.condition == "substitution_p0.2")
                    & (counts.operating_point == "low_fpr")].set_index("category")
    assert second.loc["recovered_spam", "n_cases"] == 0
    assert second.loc["new_ham_false_positive", "n_cases"] == 0
    assert second.loc["both_wrong", "n_cases"] == 3
    assert counts.n_sources.eq(4).all()
    assert len(counts) == 2 * 2 * 3 * 4
    example = result["examples"]
    recovered = example[(example.seed == 42) & (example.operating_point == "selected_f1")
                        & (example.condition == "substitution_p0.2") & (example.category == "recovered_spam")]
    assert recovered.source_id.tolist() == ["a"]
    assert recovered.reference_predicted_y.tolist() == [0]
    assert recovered.candidate_predicted_y.tolist() == [1]
    assert recovered.reference_clean_predicted_y.tolist() == [1]
    assert "subset" in read_json(tmp_path / "cross_model_analysis.json")["category_overlap"]


def test_case_selection_is_deterministic_and_handles_csv_boolean_strings(tmp_path):
    frame = case_predictions()
    first = cross_model_cases(frame, tmp_path / "first")
    shuffled = frame.sample(frac=1, random_state=19)
    shuffled["changed"] = shuffled.changed.map({True: "True", False: "False"})
    second = cross_model_cases(shuffled, tmp_path / "second")
    for key in ["counts", "examples"]:
        pd.testing.assert_frame_equal(first[key], second[key])


@pytest.mark.parametrize("damage", ["duplicate", "missing_row", "missing_condition", "wrong_label", "wrong_text", "missing_clean"])
def test_rejects_invalid_pairing(tmp_path, damage):
    frame = case_predictions()
    selector = ((frame.seed == 42) & (frame.model == "character_baseline")
                & (frame.operating_point == "selected_f1") & (frame.condition == "substitution_p0.2"))
    row = frame[selector].index[0]
    if damage == "duplicate":
        frame = pd.concat([frame, frame.loc[[row]]], ignore_index=True)
    elif damage == "missing_row":
        frame = frame.drop(row)
    elif damage == "missing_condition":
        frame = frame[~selector]
    elif damage == "wrong_label":
        frame.loc[row, ["y", "label"]] = [0, "ham"]
    elif damage == "wrong_text":
        frame.loc[row, "text"] = "different perturbation"
    elif damage == "missing_clean":
        frame = frame[frame.condition != "clean"]
    with pytest.raises(ValueError):
        cross_model_cases(frame, tmp_path)
    assert not (tmp_path / "cross_model_counts.csv").exists()


def test_validation_defaults_and_all_three_predeclared_contrasts(tmp_path):
    frame = case_predictions().query("seed == 42 and operating_point == 'selected_f1'").drop(columns="operating_point")
    word_aug = frame[frame.model == "word_baseline"].assign(model="word_augmented")
    char_aug = frame[frame.model == "character_baseline"].assign(model="character_augmented")
    result = cross_model_cases(pd.concat([frame, word_aug, char_aug], ignore_index=True), tmp_path)
    assert set(zip(result["counts"].candidate, result["counts"].reference)) == {
        ("character_baseline", "word_baseline"), ("word_augmented", "word_baseline"),
        ("character_augmented", "character_baseline")}
    assert result["counts"].operating_point.eq("fixed_threshold").all()


def test_empty_categories_write_headers_and_undefined_fractions(tmp_path):
    frame = case_predictions()
    frame["predicted_y"] = frame.y
    frame["spam_probability"] = frame.y.map({0: 0.1, 1: 0.9})
    result = cross_model_cases(frame, tmp_path)
    assert result["examples"].empty
    assert "source_id" in pd.read_csv(tmp_path / "cross_model_examples.csv").columns
    assert result["counts"].n_cases.eq(0).all()
    missing = result["counts"].n_eligible.eq(0)
    assert result["counts"].loc[missing, "fraction_of_eligible"].isna().all()
