"""Development-only human review samples and honest completion summaries."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

from .common import file_hash, object_hash, read_csv, read_json, write_csv, write_json
from .data import load_development
from .perturb import make_condition

REVIEW_TYPES = ("substitution", "space")
ANSWER_COLUMNS = ("readable_yes_no", "label_preserved_yes_no", "reviewer", "notes")
SOURCE_COLUMNS = ("source_id", "label", "original_text", "text", "eligible_words", "edited_words")


def write_manual_review(edited: pd.DataFrame, out: Path, per_class: int, seed: int,
                        kind: str = "substitution", evaluation_seed: int | None = None) -> Path:
    """Sample changed validation pairs; never overwrite a human's existing file.

    The sample-content hash deliberately matches the old substitution exporter.
    Old files remain byte-for-byte intact; their provenance is recorded separately
    by prepare_review, rather than pretending that old files had new columns.
    """
    if kind not in REVIEW_TYPES or per_class < 1:
        raise ValueError("Review requires substitution/space and a positive per-class sample size.")
    required = {*SOURCE_COLUMNS, "changed", "condition", "edit_probability"}
    if not required.issubset(edited.columns):
        raise ValueError(f"Missing review columns: {sorted(required - set(edited.columns))}")
    if edited.source_id.duplicated().any() or not edited.label.isin(["ham", "spam"]).all():
        raise ValueError("Review sources must be unique and labeled ham/spam.")
    if not edited.condition.eq(kind).all():
        raise ValueError("Review input mixes edit conditions.")
    if "partition" in edited and not edited.partition.eq("validation").all():
        raise ValueError("Only validation messages can enter development review.")
    if not edited.changed.isin([True, False]).all():
        raise ValueError("Review changed flags must be boolean.")
    samples = []
    for label in ["ham", "spam"]:
        subset = edited[(edited.label == label) & edited.changed.astype(bool)]
        samples.append(subset.sample(n=min(per_class, len(subset)), random_state=seed))
    sample = pd.concat(samples).sort_values(["label", "source_id"])
    source = sample[list(SOURCE_COLUMNS)].copy().reset_index(drop=True)
    identity = object_hash(source.to_dict(orient="records"))[:12]
    path = out / "manual_review" / f"validation_{kind}_{identity}.csv"
    source["partition"] = "validation"
    source["condition"] = kind
    source["split_seed"] = seed
    source["evaluation_edit_seed"] = "" if evaluation_seed is None else evaluation_seed
    source["edit_probability"] = sample.edit_probability.to_numpy()
    if path.exists():
        existing = read_csv(path)
        # Identical sampled text can arise under a different seed or rate. Keep
        # the old sheet and its notes, but do not reuse its conflicting provenance.
        provenance = ["partition", "condition", "split_seed", "evaluation_edit_seed", "edit_probability"]
        conflict = any(name in existing and
                       (len(existing) != len(source) or not existing[name].eq(source[name]).all())
                       for name in provenance)
        if conflict:
            identity = object_hash(source.to_dict(orient="records"))[:12]
            path = out / "manual_review" / f"validation_{kind}_{identity}.csv"
    if not path.exists():
        for name in ANSWER_COLUMNS:
            source[name] = ""
        write_csv(source, path)
    return path


def prepare_review(root: Path, config: dict, run_name: str = "development_review",
                   seed: int | None = None) -> Path:
    """Generate the two seen-edit review sheets without training or opening holdout data."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_name):
        raise ValueError("Run names may contain only letters, digits, underscores and hyphens.")
    seed = config["split_seeds"][0] if seed is None else seed
    if seed not in config["split_seeds"]:
        raise ValueError("Review seed must belong to the configured development splits.")
    processed = root / "data" / "processed"
    validation_path = processed / f"validation_seed_{seed}.csv"
    if not validation_path.is_file():
        raise ValueError("Prepared development data is missing. Run the prepare command first.")
    _, validation = load_development(root, seed)
    out = root / "results" / run_name
    files = []
    for kind in REVIEW_TYPES:
        edited = make_condition(validation, kind, config["edit_probability"],
                                config["evaluation_edit_seed"]).assign(partition="validation")
        path = write_manual_review(edited, out, config["manual_review_per_class"], seed,
                                   kind, config["evaluation_edit_seed"])
        files.append({"path": path.relative_to(out).as_posix(), "condition": kind,
                      "partition": "validation", "split_seed": seed,
                      "evaluation_edit_seed": config["evaluation_edit_seed"],
                      "edit_probability": config["edit_probability"]})
    write_json(out / "review_manifest.json", {
        "stage": "development_manual_review", "partition": "validation",
        "validation_file": validation_path.relative_to(root).as_posix(),
        "validation_sha256": file_hash(validation_path), "per_class_requested": config["manual_review_per_class"],
        "files": files, "test_predictions_computed": False,
        "scope": "Only changed validation messages; stratified by label. Human judgments are required."})
    summarize_reviews(out)
    return out


def _answer(value) -> str:
    text = str(value).strip().casefold()
    if text in {"yes", "y", "true", "1", "是"}:
        return "yes"
    if text in {"no", "n", "false", "0", "否"}:
        return "no"
    return "blank" if not text else "invalid"


def _active_files(out: Path) -> list[dict]:
    manifest_path = out / "review_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest.get("partition") != "validation":
            raise ValueError("Review manifest must identify validation data.")
        entries = manifest["files"]
    else:
        entries = []
        for path in sorted((out / "manual_review").glob("validation_*.csv")):
            match = re.fullmatch(r"validation_(substitution|space)_[a-f0-9]+\.csv", path.name)
            if match:
                entries.append({"path": path.relative_to(out).as_posix(), "condition": match[1]})
    if not entries:
        raise ValueError("No active validation review files found. Generate review samples first.")
    checked = []
    seen = set()
    for entry in entries:
        path = (out / entry["path"]).resolve()
        if path.parent != (out / "manual_review").resolve() or path in seen:
            raise ValueError("Review manifest must reference distinct files directly inside manual_review.")
        if entry.get("condition") not in REVIEW_TYPES or not path.is_file():
            raise ValueError("Review manifest references a missing file or unsupported condition.")
        seen.add(path)
        checked.append({**entry, "resolved_path": path})
    return checked


def summarize_reviews(out: Path) -> pd.DataFrame:
    """Summarize human answers. Blank/invalid answers can never be counted as passes.

    Completion requires two valid yes/no judgments and a nonempty reviewer name.
    Rates are based on completed reviews, not the dataset, and are undefined when
    no reviews are complete. A manifest limits summaries to the current samples.
    """
    details = []
    groups = []
    for entry in _active_files(out):
        frame = read_csv(entry["resolved_path"])
        required = {*SOURCE_COLUMNS, *ANSWER_COLUMNS}
        if not required.issubset(frame):
            raise ValueError(f"Review file is missing columns: {sorted(required - set(frame))}")
        if frame.source_id.duplicated().any() or not frame.label.isin(["ham", "spam"]).all():
            raise ValueError("Review sources must be unique and labeled ham/spam.")
        for key, expected in [("partition", "validation"), ("condition", entry["condition"])]:
            if key in frame and not frame[key].eq(expected).all():
                raise ValueError(f"Review file contains inconsistent {key}.")
        frame["condition"] = entry["condition"]
        frame["partition"] = "validation"
        frame["review_file"] = entry["path"]
        for name in ["split_seed", "evaluation_edit_seed", "edit_probability"]:
            if name not in frame:
                frame[name] = entry.get(name, "")
            elif name in entry and not frame[name].eq(entry[name]).all():
                raise ValueError(f"Review file provenance disagrees with manifest: {name}.")
        readable = frame.readable_yes_no.map(_answer)
        preserved = frame.label_preserved_yes_no.map(_answer)
        has_reviewer = frame.reviewer.astype(str).str.strip().ne("")
        valid = readable.isin(["yes", "no"]) & preserved.isin(["yes", "no"])
        complete = valid & has_reviewer
        passed = complete & readable.eq("yes") & preserved.eq("yes")
        invalid = readable.eq("invalid") | preserved.eq("invalid")
        frame["review_status"] = np.select([invalid, ~complete, passed],
                                            ["invalid", "incomplete", "passed"], default="failed")
        frame["readable_normalized"] = readable
        frame["label_preserved_normalized"] = preserved
        frame["reviewer_present"] = has_reviewer
        details.append(frame)
        for label in ["all", "ham", "spam"]:
            subset = frame if label == "all" else frame[frame.label == label]
            statuses = subset.review_status
            n_complete = int(statuses.isin(["passed", "failed"]).sum())
            n_passed = int(statuses.eq("passed").sum())
            groups.append({"review_file": entry["path"], "condition": entry["condition"], "label": label,
                           "n_sampled": len(subset), "n_complete": n_complete, "n_passed": n_passed,
                           "n_failed": int(statuses.eq("failed").sum()),
                           "n_incomplete": int(statuses.eq("incomplete").sum()),
                           "n_invalid": int(statuses.eq("invalid").sum()),
                           "n_reviewer_missing": int((~subset.reviewer_present).sum()),
                           "n_readability_answered": int(subset.readable_normalized.isin(["yes", "no"]).sum()),
                           "n_label_preservation_answered": int(subset.label_preserved_normalized.isin(["yes", "no"]).sum()),
                           "pass_fraction_among_complete": n_passed / n_complete if n_complete else np.nan})
    summary = pd.DataFrame(groups)
    all_details = pd.concat(details, ignore_index=True)
    write_csv(summary, out / "review_summary.csv")
    write_csv(all_details, out / "review_details.csv")
    write_csv(all_details[all_details.review_status != "passed"], out / "review_issues.csv")
    return summary
