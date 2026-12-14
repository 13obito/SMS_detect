"""Paired, descriptive error analysis; no fitting or model selection occurs here."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import write_csv, write_json


CONTRASTS = (
    ("character_baseline", "word_baseline"),
    ("word_augmented", "word_baseline"),
    ("character_augmented", "character_baseline"),
)
PAIR_KEYS = ["seed", "source_id", "condition", "operating_point"]
GROUP_KEYS = ["seed", "condition", "operating_point"]
CATEGORIES = {
    "recovered_spam": "Reference misses spam and candidate detects it.",
    "new_ham_false_positive": "Reference correctly accepts ham and candidate flags it as spam.",
    "both_wrong": "Both models misclassify the same source in this condition.",
    "perturbation_recovery": (
        "Changed spam detected by the reference on clean text, missed by the reference "
        "after editing, and detected by the candidate after editing."
    ),
}


def _validated_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    if "operating_point" not in frame:
        frame["operating_point"] = "fixed_threshold"
    required = [*PAIR_KEYS, "model", "label", "y", "original_text", "text", "changed",
                "predicted_y", "spam_probability", "threshold"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Paired analysis is missing columns: {sorted(missing)}")
    if frame.empty or frame[required].isna().any().any():
        raise ValueError("Paired analysis requires nonempty predictions with no missing values.")
    if frame.duplicated(["model", *PAIR_KEYS]).any():
        raise ValueError("Duplicate paired source/model/seed/condition/operating-point predictions.")
    for column in ["source_id", "model", "condition", "operating_point"]:
        if not frame[column].map(lambda value: isinstance(value, str) and bool(value)).all():
            raise ValueError(f"{column} must contain nonempty strings.")
    if not frame[["original_text", "text"]].map(lambda value: isinstance(value, str)).all().all():
        raise ValueError("Original and evaluated texts must be strings.")
    if not frame.y.isin([0, 1]).all() or not frame.predicted_y.isin([0, 1]).all():
        raise ValueError("Paired analysis requires binary labels and predictions.")
    if not frame.label.eq(frame.y.map({0: "ham", 1: "spam"})).all():
        raise ValueError("Text labels and numeric labels disagree.")
    for column in ["spam_probability", "threshold"]:
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(f"{column} must be numeric.") from error
        if not np.isfinite(frame[column]).all():
            raise ValueError(f"{column} must be finite.")
    if not frame.spam_probability.between(0, 1).all():
        raise ValueError("Spam probabilities must be in [0, 1].")
    # Avoid bool('False') == True when processing externally loaded CSV files.
    boolean_values = {"true": True, "false": False, "1": True, "0": False}
    changed = frame.changed.map(lambda value: boolean_values.get(str(value).lower()))
    if changed.isna().any():
        raise ValueError("Changed flags must be boolean values.")
    frame["changed"] = changed.astype(bool)
    if not frame.changed.eq(frame.text.ne(frame.original_text)).all():
        raise ValueError("Changed flags disagree with the original and evaluated texts.")

    # Every condition must refer to the same clean sources for this fitted run.
    for _, fitted in frame.groupby(["model", "seed", "operating_point"], sort=False):
        clean = fitted[fitted.condition == "clean"].set_index("source_id")
        if clean.empty:
            raise ValueError("Every fitted run requires clean counterparts for paired analysis.")
        if clean.changed.any():
            raise ValueError("Clean counterparts must contain the original text.")
        for _, condition in fitted.groupby("condition", sort=False):
            if set(condition.source_id) != set(clean.index):
                raise ValueError("Each condition must contain the complete set of paired clean sources.")
            aligned = clean.loc[condition.source_id]
            for column in ["label", "y", "original_text"]:
                if not np.array_equal(condition[column].to_numpy(), aligned[column].to_numpy()):
                    raise ValueError(f"Clean counterpart mismatch in {column}.")
    return frame


def _pair(frame: pd.DataFrame, candidate: str, reference: str) -> pd.DataFrame:
    common = ["label", "y", "original_text", "text", "changed"]
    if "group_id" in frame:
        common.append("group_id")
    predictions = ["predicted_y", "spam_probability", "threshold"]
    left = frame[frame.model == reference][[*PAIR_KEYS, *common, *predictions]]
    right = frame[frame.model == candidate][[*PAIR_KEYS, *common, *predictions]]
    paired = left.merge(right, on=PAIR_KEYS, how="outer", validate="1:1",
                        suffixes=("_reference", "_candidate"), indicator=True)
    if not paired._merge.eq("both").all():
        raise ValueError(f"Incomplete paired predictions for {candidate} versus {reference}.")
    for column in common:
        if not paired[column + "_reference"].eq(paired[column + "_candidate"]).all():
            raise ValueError(f"Model counterparts disagree in {column}: {candidate} versus {reference}.")
    result = paired[PAIR_KEYS].copy()
    result["candidate"] = candidate
    result["reference"] = reference
    for column in common:
        result[column] = paired[column + "_reference"]
    for model_role in ["reference", "candidate"]:
        for column in predictions:
            result[model_role + "_" + column] = paired[column + "_" + model_role]
        clean = frame[(frame.model == (reference if model_role == "reference" else candidate))
                      & (frame.condition == "clean")]
        clean_keys = ["seed", "source_id", "operating_point"]
        clean = clean[[*clean_keys, *predictions]].rename(
            columns={column: model_role + "_clean_" + column for column in predictions})
        result = result.merge(clean, on=clean_keys, how="left", validate="m:1")
    return result.sort_values([*GROUP_KEYS, "source_id"]).reset_index(drop=True)


def cross_model_cases(predictions: pd.DataFrame, out: Path,
                      examples_per_category: int = 3) -> dict[str, pd.DataFrame]:
    """Write counts and examples and return ``{'counts': ..., 'examples': ...}``.

    Comparisons are the three predeclared bootstrap contrasts, when both models
    are available. Counts and up to N examples are produced separately for each
    seed, condition, operating point and category. Examples are the first source
    IDs in lexical order, not the best-performing seed or largest score change.
    Categories overlap: perturbation_recovery is a subset of recovered_spam.
    No category counts should be summed into a count of independent messages.

    ``n_eligible`` is the reference-error/acceptance denominator relevant to a
    category, and ``fraction_of_eligible`` is blank when that denominator is zero.
    Input frames without operating_point (fixed-setting validation comparisons)
    receive the explicit label ``fixed_threshold``.
    """
    if not isinstance(examples_per_category, int) or examples_per_category < 1:
        raise ValueError("examples_per_category must be a positive integer.")
    frame = _validated_predictions(predictions)
    models = set(frame.model)
    contrasts = [(candidate, reference) for candidate, reference in CONTRASTS
                 if candidate in models and reference in models]
    if not contrasts:
        raise ValueError("No complete predeclared model contrast is available.")
    counts, examples = [], []
    example_columns = None
    for candidate, reference in contrasts:
        paired = _pair(frame, candidate, reference)
        example_columns = [*paired.columns, "category"]
        for identity_values, group in paired.groupby(GROUP_KEYS, sort=True):
            identity = {**dict(zip(GROUP_KEYS, identity_values)),
                        "candidate": candidate, "reference": reference}
            spam = group.y.eq(1)
            reference_wrong = group.reference_predicted_y.ne(group.y)
            candidate_wrong = group.candidate_predicted_y.ne(group.y)
            missed_spam = spam & reference_wrong
            accepted_ham = ~spam & ~reference_wrong
            broken_by_edit = (spam & group.changed & group.condition.ne("clean")
                              & group.reference_clean_predicted_y.eq(1) & reference_wrong)
            eligible = {
                "recovered_spam": missed_spam,
                "new_ham_false_positive": accepted_ham,
                "both_wrong": pd.Series(True, index=group.index),
                "perturbation_recovery": broken_by_edit,
            }
            selected = {
                "recovered_spam": missed_spam & ~candidate_wrong,
                "new_ham_false_positive": accepted_ham & candidate_wrong,
                "both_wrong": reference_wrong & candidate_wrong,
                "perturbation_recovery": broken_by_edit & ~candidate_wrong,
            }
            for category in CATEGORIES:
                denominator, number = int(eligible[category].sum()), int(selected[category].sum())
                counts.append({**identity, "category": category,
                               "n_sources": len(group), "n_spam": int(spam.sum()),
                               "n_ham": int((~spam).sum()), "n_changed": int(group.changed.sum()),
                               "n_eligible": denominator, "n_cases": number,
                               "fraction_of_eligible": number / denominator if denominator else np.nan})
                examples.append(group[selected[category]].head(examples_per_category).assign(category=category))
    count_frame = pd.DataFrame(counts).sort_values(
        ["candidate", "reference", *GROUP_KEYS, "category"]).reset_index(drop=True)
    example_frame = pd.concat(examples, ignore_index=True)[example_columns].sort_values(
        ["candidate", "reference", *GROUP_KEYS, "category", "source_id"]).reset_index(drop=True)
    write_csv(count_frame, out / "cross_model_counts.csv")
    write_csv(example_frame, out / "cross_model_examples.csv")
    write_json(out / "cross_model_analysis.json", {
        "contrasts": [{"candidate": c, "reference": r} for c, r in contrasts],
        "categories": CATEGORIES,
        "category_overlap": "perturbation_recovery is a subset of recovered_spam; do not sum categories.",
        "count_unit": "Source message within one fitted seed, condition, operating point and contrast.",
        "repeated_sources": "Seeds and edited variants share sources; rows are not independent test samples.",
        "example_selection": "First source IDs in lexical order within each seed/condition/operating point/category.",
        "examples_per_category": examples_per_category,
        "fraction_denominators": {
            "recovered_spam": "Reference false negatives among spam.",
            "new_ham_false_positive": "Reference true negatives among ham.",
            "both_wrong": "All source messages in this condition.",
            "perturbation_recovery": "Changed spam that reference detected clean but missed after editing.",
        },
        "missing_fraction": "Blank when n_eligible is zero; counts remain zero.",
    })
    return {"counts": count_frame, "examples": example_frame}
