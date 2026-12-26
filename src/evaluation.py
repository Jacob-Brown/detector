"""Metrics and report rendering.

All rendering goes through :class:`src.label_manager.LabelManager`, so reports
only ever contain canonical obfuscator names - never dataset paths, repository
owners or raw label fragments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "ClassificationMetrics",
    "compute_metrics",
    "format_confusion_matrix",
    "format_training_report",
    "format_detection_report",
    "RULE_HEAVY",
    "RULE_LIGHT",
]

RULE_HEAVY = "=" * 48
RULE_LIGHT = "-" * 48


@dataclass
class ClassificationMetrics:
    accuracy: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0
    per_class: Dict[str, Dict[str, float]] = field(default_factory=dict)
    confusion: Dict[str, Dict[str, int]] = field(default_factory=dict)
    support: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "weighted_f1": round(self.weighted_f1, 4),
            "support": self.support,
            "per_class": {
                name: {key: round(value, 4) if isinstance(value, float) else value for key, value in metrics.items()}
                for name, metrics in self.per_class.items()
            },
            "confusion": self.confusion,
        }


def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Optional[Sequence[str]] = None,
) -> ClassificationMetrics:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    y_true = list(y_true)
    y_pred = list(y_pred)
    label_list = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    if not y_true:
        return ClassificationMetrics()
    index = {label: position for position, label in enumerate(label_list)}
    true_indices = [index.get(value, -1) for value in y_true]
    pred_indices = [index.get(value, -1) for value in y_pred]
    matrix = confusion_matrix(true_indices, pred_indices, labels=list(range(len(label_list))))
    precision, recall, f1, support = precision_recall_fscore_support(
        true_indices, pred_indices, labels=list(range(len(label_list))), zero_division=0
    )
    per_class: Dict[str, Dict[str, float]] = {}
    for position, name in enumerate(label_list):
        per_class[name] = {
            "precision": float(precision[position]),
            "recall": float(recall[position]),
            "f1": float(f1[position]),
            "support": int(support[position]),
        }
    accuracy = float(np.mean([a == b for a, b in zip(true_indices, pred_indices)])) if y_true else 0.0
    present = [position for position, count in enumerate(support) if count > 0]
    macro = float(np.mean([f1[position] for position in present])) if present else 0.0
    total = float(sum(support)) or 1.0
    weighted = float(sum(f1[position] * support[position] for position in present) / total)
    confusion = {
        true_label: {
            pred_label: int(matrix[row][column])
            for column, pred_label in enumerate(label_list)
            if matrix[row][column]
        }
        for row, true_label in enumerate(label_list)
        if matrix[row].sum()
    }
    return ClassificationMetrics(
        accuracy=accuracy,
        macro_f1=macro,
        weighted_f1=weighted,
        per_class=per_class,
        confusion=confusion,
        support=len(y_true),
    )


def format_confusion_matrix(confusion: Dict[str, Dict[str, int]], limit: int = 12) -> List[str]:
    if not confusion:
        return ["(no predictions)"]
    labels = sorted(confusion)
    truncated = labels[:limit]
    header = " " * 24 + " ".join(f"{label[:8]:>8s}" for label in truncated)
    lines = [header]
    for true_label in truncated:
        row = confusion.get(true_label, {})
        cells = " ".join(f"{row.get(pred, 0):8d}" for pred in truncated)
        lines.append(f"{true_label[:22]:22s} {cells}")
    if len(labels) > limit:
        lines.append(f"... {len(labels) - limit} more classes omitted")
    return lines


def _count_block(counts: Dict[str, int], label_manager, *, indent: str = "  ") -> List[str]:
    lines: List[str] = []
    for class_key, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        label = label_manager.label_from_class_key(class_key)
        if label.version:
            lines.append(f"{indent}{label.display_name}: {count:,}")
        else:
            lines.append(f"{indent}{label.family}: {count:,}")
    return lines


def format_training_report(
    *,
    label_manager,
    dataset_stats: Dict[str, object],
    evaluation: Dict[str, object],
    class_counts: Dict[str, int],
    version_counts: Dict[str, int],
    underrepresented: Sequence[str],
    duration_seconds: float,
    model_files: Sequence[Tuple[str, int]],
    extra_notes: Sequence[str] = (),
) -> str:
    """Render the human-readable training report."""
    lines: List[str] = [RULE_HEAVY, "              TRAINING REPORT", RULE_HEAVY, ""]
    total = dataset_stats.get("accepted", 0)
    lines.append(f"Total samples: {total:,}")
    lines.append("")
    lines.append("Dataset intake:")
    lines.append(f"  Discovered:            {dataset_stats.get('discovered', 0):,}")
    lines.append(f"  Accepted:              {dataset_stats.get('accepted', 0):,}")
    lines.append(f"  Rejected:              {dataset_stats.get('rejected', 0):,}")
    lines.append(f"    label conflicts:     {dataset_stats.get('rejected_label_conflict', 0):,}")
    lines.append(f"    unreadable/invalid:  {dataset_stats.get('rejected_invalid', 0):,}")
    lines.append(f"    unknown label:       {dataset_stats.get('rejected_label', 0):,}")
    lines.append(f"  Exact duplicates:      {dataset_stats.get('duplicates_exact', 0):,}")
    lines.append(f"  Near-duplicate groups: {dataset_stats.get('near_duplicate_groups', 0):,}")
    lines.append(f"  Verified labels:       {dataset_stats.get('verified_labels', 0):,}")
    lines.append(f"  Unverified labels:     {dataset_stats.get('unverified_labels', 0):,}")
    splits = dataset_stats.get("splits", {})
    lines.append("")
    lines.append("Split sizes:")
    lines.append(f"  Train:      {splits.get('train', 0):,}")
    lines.append(f"  Validation: {splits.get('validation', 0):,}")
    lines.append(f"  Test:       {splits.get('test', 0):,}")
    lines.append("")
    lines.append("Obfuscator distribution (accepted samples):")
    by_family: Dict[str, List[str]] = {}
    for class_key in sorted(class_counts):
        label = label_manager.label_from_class_key(class_key)
        by_family.setdefault(label.family, []).append(class_key)
    for family in sorted(by_family):
        lines.append(f"{family}:")
        for class_key in by_family[family]:
            label = label_manager.label_from_class_key(class_key)
            display = label.version_display or "unknown version"
            lines.append(f"  {display:>8s}: {class_counts[class_key]:,}")
    lines.append("")
    if underrepresented:
        lines.append("Underrepresented versions (< minimum samples, not reliably classifiable):")
        for class_key in underrepresented:
            label = label_manager.label_from_class_key(class_key)
            lines.append(f"  {label.display_name}: {version_counts.get(class_key, 0)}")
        lines.append("")
    lines.append(RULE_LIGHT)
    lines.append("Model evaluation")
    lines.append("")
    for split_name in ("validation", "test"):
        metrics = evaluation.get(split_name) or {}
        family = metrics.get("family") or {}
        version = metrics.get("version") or {}
        gate = metrics.get("gate") or {}
        if not family:
            continue
        lines.append(f"{split_name.capitalize()} split ({family.get('support', 0):,} samples):")
        if gate:
            lines.append(f"  Obfuscation gate acc:  {gate.get('accuracy', 0.0) * 100:5.1f}%")
        lines.append(f"  Family accuracy:       {family.get('accuracy', 0.0) * 100:5.1f}%")
        lines.append(f"  Family macro F1:       {family.get('macro_f1', 0.0) * 100:5.1f}%")
        lines.append(f"  Version accuracy:      {version.get('accuracy', 0.0) * 100:5.1f}%")
        lines.append(f"  Version macro F1:      {version.get('macro_f1', 0.0) * 100:5.1f}%")
        lines.append("")
    per_class = ((evaluation.get("test") or {}).get("family") or {}).get("per_class") or {}
    if per_class:
        lines.append("Per-class family precision / recall / F1 (test):")
        for class_key, metrics in sorted(per_class.items()):
            label = label_manager.label_from_class_key(class_key)
            lines.append(
                "  {name:24s} P {p:5.1f}%  R {r:5.1f}%  F1 {f:5.1f}%  n={n}".format(
                    name=label.display_name[:24],
                    p=metrics.get("precision", 0) * 100,
                    r=metrics.get("recall", 0) * 100,
                    f=metrics.get("f1", 0) * 100,
                    n=metrics.get("support", 0),
                )
            )
        lines.append("")
    rejection = (evaluation.get("test") or {}).get("rejection") or {}
    if rejection:
        lines.append("Rejection / unknown handling (test):")
        lines.append(f"  Clean scripts rejected as obfuscated: {rejection.get('clean_false_positive_rate', 0.0) * 100:5.1f}%")
        lines.append(f"  Obfuscated accepted with family:     {rejection.get('obfuscated_coverage', 0.0) * 100:5.1f}%")
        lines.append(f"  Version resolved when available:     {rejection.get('version_resolution', 0.0) * 100:5.1f}%")
        lines.append(f"  Unknown-obfuscator rate:             {rejection.get('unknown_rate', 0.0) * 100:5.1f}%")
        lines.append("")
    lines.append(f"Training duration: {duration_seconds / 60.0:.1f} min")
    if model_files:
        lines.append("Model files:")
        for name, size in model_files:
            lines.append(f"  {name:28s} {size / 1024.0:8.1f} KB")
    for note in extra_notes:
        lines.append(f"Note: {note}")
    lines.append("")
    lines.append(RULE_HEAVY)
    return "\n".join(lines)


def format_detection_report(
    *,
    file_label: str,
    file_size: int,
    headline: str,
    confidence_line: str,
    family_probabilities: Sequence[Tuple[str, float]],
    structural: Sequence[Tuple[str, str]],
    extra_lines: Sequence[str] = (),
    verbose_lines: Sequence[str] = (),
) -> str:
    lines: List[str] = [RULE_HEAVY, "          LUAU OBFUSCATOR DETECTOR", RULE_HEAVY, ""]
    lines.append(f"File: {file_label}")
    lines.append(f"File size: {file_size / 1024.0:.1f} KB")
    lines.append("")
    lines.append(headline)
    lines.append("")
    lines.append(confidence_line)
    if family_probabilities:
        lines.append("")
        lines.append("Family probabilities:")
        for name, probability in family_probabilities:
            lines.append(f"  {name:<16s}{probability * 100:5.1f}%")
    if structural:
        lines.append("")
        lines.append("Structural analysis:")
        for name, value in structural:
            lines.append(f"  {name}: {value}")
    if extra_lines:
        lines.append("")
        lines.extend(extra_lines)
    if verbose_lines:
        lines.append("")
        lines.append("Details:")
        lines.extend(verbose_lines)
    lines.append("")
    lines.append(RULE_HEAVY)
    return "\n".join(lines)
