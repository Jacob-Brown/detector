"""Dataset discovery, ingestion and provenance tracking.

The loader answers one question: *which labelled obfuscated Luau samples exist
on disk, and where did each of them come from?*  It never decides display
names - that is :mod:`src.label_manager`'s job - and it never guesses labels
from file names.

Supported layouts
-----------------
``<root>/<family>/<version>/sample.lua``
    The canonical layout (e.g. ``datasets/raw/luraph/v15.2/``).

``<root>/<owner>/<repo>/<family>/<version>/sample.lua``
    Irregular repository dumps.  Owner/repo components are treated as
    provenance and discarded from the label.

``<root>/Luraph_15_2/sample.lua``
    Flat, separator-mangled directory names.

Metadata side-cars
    ``metadata.csv`` / ``metadata.json`` / ``metadata.jsonl`` /
    ``metadata.parquet`` mapping relative file paths to labels.  Column names
    are auto-detected (``path``/``file``/``filename``, ``label``/``obfuscator``
    + ``version``).

Remote sources
    ``import_git`` (shallow sparse clone) and ``import_huggingface`` (requires
    the optional ``datasets`` package).

Every :class:`SampleRef` carries its provenance: source kind, URI, repository
relative path and the original raw label.  Provenance is stored separately from
the model label and is never rendered as an obfuscator name.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .label_evidence import extract_declared_evidence
from .label_manager import CanonicalLabel, LabelManager
from .preprocessing import SourceReadError, is_binary, read_source

__all__ = [
    "DataSource",
    "SampleRef",
    "ValidationResult",
    "DatasetLoader",
    "ImportError_",
]

SUPPORTED_EXTENSIONS = {".lua", ".luau"}
METADATA_NAMES = {
    "metadata.csv", "metadata.json", "metadata.jsonl", "metadata.parquet",
    "labels.csv", "labels.json", "labels.jsonl", "labels.parquet",
    "manifest.csv", "manifest.json", "manifest.jsonl",
}


class ImportError_(RuntimeError):
    """Raised when a remote dataset cannot be materialised."""


@dataclass
class DataSource:
    kind: str  # local | git | huggingface
    uri: str
    root: Path
    license: Optional[str] = None
    notes: str = ""
    commit: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "uri": self.uri,
            "root": str(self.root),
            "license": self.license,
            "notes": self.notes,
            "commit": self.commit,
        }


@dataclass
class SampleRef:
    path: Path
    rel_path: str
    raw_label: str
    label: CanonicalLabel
    source: DataSource
    size: int

    @property
    def provenance(self) -> Dict[str, object]:
        return {
            "source_kind": self.source.kind,
            "source_uri": self.source.uri,
            "source_license": self.source.license,
            "rel_path": self.rel_path,
            "raw_label": self.raw_label,
        }


@dataclass
class ValidationResult:
    accepted: bool
    verified: bool
    reason: str = ""
    declared_family: Optional[str] = None
    declared_version: Optional[str] = None
    evidence_snippet: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "accepted": self.accepted,
            "verified": self.verified,
            "reason": self.reason,
            "declared_family": self.declared_family,
            "declared_version": self.declared_version,
        }


class DatasetLoader:
    """Recursively discovers labelled Lua/Luau samples."""

    def __init__(
        self,
        label_manager: LabelManager,
        *,
        min_bytes: int = 32,
        max_bytes: int = 8 * 1024 * 1024,
        require_known_family: bool = True,
        validate_labels: bool = True,
        reject_conflicts: bool = True,
    ):
        self.labels = label_manager
        self.min_bytes = min_bytes
        self.max_bytes = max_bytes
        self.require_known_family = require_known_family
        self.validate_labels = validate_labels
        self.reject_conflicts = reject_conflicts
        self.rejected: List[Dict[str, object]] = []

    # ------------------------------------------------------------------ sources
    def local_source(self, root: Path | str, *, license: Optional[str] = None) -> DataSource:
        return DataSource(kind="local", uri=str(Path(root).resolve()), root=Path(root).resolve(), license=license)

    def import_git(
        self,
        url: str,
        destination: Path | str,
        *,
        sparse: Optional[Sequence[str]] = None,
        depth: int = 1,
        license: Optional[str] = None,
    ) -> DataSource:
        """Shallow-clone a Git repository (optionally sparse) into *destination*."""
        destination = Path(destination)
        if destination.exists() and any(destination.iterdir()):
            commit = self._git(destination, "rev-parse", "HEAD", check=False)
            return DataSource("git", url, destination, license, "already present", commit.strip() or None)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if shutil.which("git") is None:
            raise ImportError_("git executable not found in PATH")
        command = ["git", "clone", "--depth", str(depth), "--filter=blob:none"]
        if sparse:
            command += ["--no-checkout"]
        command += [url, str(destination)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise ImportError_(f"git clone failed for {url}: {result.stderr.strip()[:400]}")
        if sparse:
            subprocess.run(["git", "sparse-checkout", "init", "--cone"], cwd=destination, capture_output=True)
            subprocess.run(["git", "sparse-checkout", "set", *sparse], cwd=destination, capture_output=True)
            checkout = subprocess.run(["git", "checkout", "HEAD"], cwd=destination, capture_output=True, text=True)
            if checkout.returncode != 0:
                raise ImportError_(f"git sparse checkout failed for {url}: {checkout.stderr.strip()[:400]}")
        commit = self._git(destination, "rev-parse", "HEAD", check=False)
        return DataSource("git", url, destination, license, "", commit.strip() or None)

    def import_huggingface(
        self,
        dataset_name: str,
        destination: Path | str,
        *,
        split: str = "train",
        text_field: Optional[str] = None,
        label_field: Optional[str] = None,
        version_field: Optional[str] = None,
        license: Optional[str] = None,
    ) -> DataSource:
        """Materialise a Hugging Face dataset as ``.lua`` files plus a metadata file.

        Requires the optional ``datasets`` package (``pip install datasets``).
        The dataset's own licence/access conditions must permit local use; they
        are recorded in the returned :class:`DataSource`.
        """
        try:
            import datasets  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError_(
                "Hugging Face import needs the optional 'datasets' package: pip install datasets"
            ) from exc
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        dataset = datasets.load_dataset(dataset_name, split=split)
        if not dataset:
            raise ImportError_(f"dataset {dataset_name!r} split {split!r} is empty")
        columns = set(dataset.column_names)
        text_field = text_field or ("content" if "content" in columns else "text" if "text" in columns else None)
        if text_field is None:
            raise ImportError_(
                f"cannot infer a text column for {dataset_name!r}; columns are {sorted(columns)}"
            )
        label_field = label_field or ("label" if "label" in columns else "obfuscator" if "obfuscator" in columns else None)
        records = []
        for index, row in enumerate(dataset):
            text = row.get(text_field)
            if not isinstance(text, str) or len(text) < self.min_bytes:
                continue
            raw_label = ""
            if label_field and row.get(label_field) is not None:
                raw_label = str(row[label_field])
            if version_field and row.get(version_field) is not None:
                raw_label = f"{raw_label}/{row[version_field]}"
            relative = Path(f"sample_{index:06d}.lua")
            (destination / relative).write_text(text, encoding="utf-8")
            records.append({"path": str(relative), "label": raw_label})
        self._write_metadata(destination / "metadata.json", records)
        return DataSource("huggingface", dataset_name, destination, license, f"split={split}")

    # ----------------------------------------------------------------- scanning
    def scan(
        self,
        roots: Sequence[Path | str],
        *,
        sources: Optional[Dict[str, DataSource]] = None,
    ) -> Iterator[SampleRef]:
        for root in roots:
            root_path = Path(root)
            if root_path.is_file():
                parent = root_path.parent
                grandparent = parent.parent
                raw = f"{grandparent.name}/{parent.name}" if grandparent.name else parent.name
                yield from self._scan_file(
                    root_path,
                    self.local_source(parent),
                    root=parent,
                    metadata={root_path.name: raw},
                )
                continue
            if not root_path.exists():
                self.rejected.append({"path": str(root_path), "reason": "missing-root"})
                continue
            source = (sources or {}).get(str(root_path.resolve())) or self.local_source(root_path)
            for sample in self._scan_directory(root_path, source):
                yield sample

    def _scan_directory(
        self,
        root: Path,
        source: DataSource,
    ) -> Iterator[SampleRef]:
        metadata_cache: Dict[Path, Dict[str, str]] = {}

        def metadata_for(directory: Path) -> Dict[str, str]:
            """Merge metadata side-cars from the scan root down to *directory*."""
            chain = []
            current = directory
            while True:
                chain.append(current)
                if current == root or current.parent == current:
                    break
                current = current.parent
            merged: Dict[str, str] = {}
            for item in reversed(chain):
                if item not in metadata_cache:
                    metadata_cache[item] = self._load_metadata(item, root=root)
                merged.update(metadata_cache[item])
            return merged

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                name for name in dirnames if name not in {".git", "__pycache__", "node_modules", ".venv"}
            )
            directory = Path(dirpath)
            # Metadata side-cars may live at the scan root or in any
            # sub-directory (e.g. per-batch label sheets).
            metadata = metadata_for(directory)
            for filename in sorted(filenames):
                path = directory / filename
                if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                yield from self._scan_file(path, source, root=root, metadata=metadata)

    def _scan_file(
        self,
        path: Path,
        source: DataSource,
        *,
        root: Optional[Path] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Iterator[SampleRef]:
        try:
            size = path.stat().st_size
        except OSError as exc:
            self.rejected.append({"path": str(path), "reason": f"stat-failed:{exc}"})
            return
        if size < self.min_bytes or size > self.max_bytes:
            self.rejected.append({"path": str(path), "reason": f"size-out-of-range:{size}"})
            return
        try:
            with open(path, "rb") as handle:
                head = handle.read(4096)
        except OSError as exc:
            self.rejected.append({"path": str(path), "reason": f"unreadable:{type(exc).__name__}"})
            return
        if is_binary(head):
            self.rejected.append({"path": str(path), "reason": "binary-payload"})
            return
        root = root or path.parent
        try:
            rel_path = str(path.relative_to(root))
        except ValueError:
            rel_path = path.name

        raw_label = (metadata or {}).get(rel_path)
        if raw_label is None:
            raw_label = self._label_from_path(path, root)
        if not raw_label:
            self.rejected.append({"path": str(path), "reason": "no-label"})
            return

        label = self.labels.parse(raw_label, source=str(path))
        if label.family_key == "unknown":
            self.rejected.append({"path": str(path), "reason": f"unknown-family:{raw_label}"})
            return
        if self.require_known_family and not label.family_key:
            self.rejected.append({"path": str(path), "reason": "empty-label"})
            return
        yield SampleRef(
            path=path,
            rel_path=rel_path,
            raw_label=raw_label,
            label=label,
            source=source,
            size=size,
        )

    def _label_from_path(self, path: Path, root: Path) -> str:
        """Infer a candidate label from the directory chain, never from the file name.

        Handles all of these from the same code path::

            datasets/raw/luraph/v15.2/x.lua          (scan datasets/raw)
            datasets/raw/luraph/v15.2/x.lua          (scan datasets/raw/luraph)
            repo/owner/luraph/v15.2/x.lua            (scan repo)
            samples/Luraph_15_2/x.lua                (scan samples)

        Earlier (closer to the file) components win over generic prefixes.
        """
        try:
            relative = path.relative_to(root)
        except ValueError:
            relative = Path(path.name)
        directories = list(relative.parts[:-1])
        candidates: List[str] = []
        ancestors: List[str] = []
        for ancestor in (root.parent.name, root.name):
            if ancestor and ancestor.lower() not in {"", ".", "..", "raw", "datasets", "data", "corpus", "staging", "samples"}:
                ancestors.append(ancestor)
        if ancestors:
            candidates.append("/".join(ancestors + directories))
        if root.name:
            candidates.append("/".join([root.name] + directories))
        if directories:
            candidates.append("/".join(directories))
            candidates.extend("/".join(directories[start:]) for start in range(1, len(directories)))
        best: Optional[str] = None
        best_score = -1
        for candidate in candidates:
            if not candidate:
                continue
            label = self.labels.parse(candidate)
            if label.family_key == "unknown":
                continue
            # Prefer candidates that resolve a concrete version, then those that
            # keep more path context (the label manager discards prefixes anyway).
            score = (2 if label.version else 0) + (1 if not any(i.startswith("ignored-prefix") for i in label.issues) else 0)
            if score > best_score:
                best_score = score
                best = candidate
        if best:
            return best
        if directories:
            return "/".join(directories[-2:]) if len(directories) >= 2 else directories[-1]
        return ""

    # ------------------------------------------------------------- validation
    def validate(self, sample: SampleRef) -> ValidationResult:
        """Check a sample's label against the banner its own content declares."""
        try:
            text = read_source(sample.path, max_bytes=64 * 1024)
        except SourceReadError as exc:
            return ValidationResult(False, False, f"unreadable:{exc}")
        if is_binary(text.encode("utf-8", errors="replace")):
            return ValidationResult(False, False, "binary")
        if not self.validate_labels:
            return ValidationResult(True, False, "unchecked")
        evidence = extract_declared_evidence(text, self.labels)
        if not evidence.found:
            return ValidationResult(True, False, "no-declared-evidence")
        if evidence.ambiguous:
            return ValidationResult(True, False, "ambiguous-declared-evidence", evidence.family_key, evidence.version)
        if evidence.family_key != sample.label.family_key:
            if sample.label.family_key == "none":
                return ValidationResult(
                    not self.reject_conflicts, False, "labelled-clean-but-declares:" + evidence.family_key,
                    evidence.family_key, evidence.version, evidence.snippet,
                )
            return ValidationResult(
                not self.reject_conflicts,
                False,
                f"label-conflict:path={sample.label.family_key},content={evidence.family_key}",
                evidence.family_key,
                evidence.version,
                evidence.snippet,
            )
        return ValidationResult(True, True, "verified", evidence.family_key, evidence.version, evidence.snippet)

    # --------------------------------------------------------------- metadata
    def _load_metadata(self, directory: Path, *, root: Optional[Path] = None) -> Dict[str, str]:
        """Load metadata side-cars, returning keys relative to the scan *root*."""
        mapping: Dict[str, str] = {}
        prefix = ""
        if root is not None:
            try:
                prefix = str(directory.relative_to(root)).replace("\\", "/")
            except ValueError:
                prefix = ""
            prefix = "" if prefix in ("", ".") else prefix.rstrip("/") + "/"
        for name in sorted(METADATA_NAMES):
            path = directory / name
            if not path.exists():
                continue
            try:
                rows = self._read_metadata_file(path)
            except Exception as exc:  # corrupted metadata must not abort a run
                self.rejected.append({"path": str(path), "reason": f"metadata-unreadable:{exc}"})
                continue
            for row in rows:
                rel = row.get("path") or row.get("file") or row.get("filename")
                if not rel:
                    continue
                label = row.get("label")
                if not label:
                    obfuscator = row.get("obfuscator") or row.get("family") or ""
                    version = row.get("version") or ""
                    label = f"{obfuscator}/{version}" if version else str(obfuscator)
                if label:
                    key = str(rel).replace("\\", "/")
                    if prefix and not key.startswith(prefix):
                        key = prefix + key
                    mapping[key] = str(label)
        return mapping

    def _read_metadata_file(self, path: Path) -> List[Dict[str, str]]:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as handle:
                return [dict(row) for row in csv.DictReader(handle)]
        if suffix == ".jsonl":
            records = []
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
            return records
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                for key in ("samples", "records", "data", "items"):
                    if key in payload and isinstance(payload[key], list):
                        return payload[key]
                return [{"path": key, "label": value} for key, value in payload.items() if isinstance(value, str)]
            if isinstance(payload, list):
                return payload
            return []
        if suffix == ".parquet":
            try:
                import pandas  # type: ignore
            except Exception as exc:  # pragma: no cover - optional dependency
                raise ImportError_("parquet metadata requires pandas/pyarrow") from exc
            frame = pandas.read_parquet(path)
            return frame.astype(str).to_dict(orient="records")
        return []

    def _write_metadata(self, path: Path, records: List[Dict[str, str]]) -> None:
        path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _git(cwd: Path, *args: str, check: bool = True) -> str:
        result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
        if check and result.returncode != 0:
            raise ImportError_(f"git {' '.join(args)} failed: {result.stderr.strip()[:300]}")
        return result.stdout

    def sha256(self, path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
