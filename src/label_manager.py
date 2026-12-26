"""Central canonical label registry for the obfuscator detector.

Everything the detector *shows* to a human comes from this module. Dataset folder
names, repository owners, Hugging Face usernames and file names are treated as
provenance only: they are never rendered as obfuscator names.

The mapping is configuration driven (``src/config/labels.json``) so new
obfuscators, aliases and versions can be registered without touching any other
module.

Examples
--------
>>> from src.label_manager import LabelManager
>>> lm = LabelManager.load()
>>> lm.parse("terrorlua/luraph/v15,2/sample_001.lua").display_name
'Luraph v15.2'
>>> lm.parse("samples/Luraph_15_2").display_name
'Luraph v15.2'
>>> lm.parse("luraph-v15.2").display_name
'Luraph v15.2'
>>> lm.parse("moonsec/v3").display_name
'MoonSec V3'
>>> lm.parse("prometheus/roblox").display_name
'Prometheus'
"""

from __future__ import annotations

import copy
import json
import re
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "CanonicalLabel",
    "LabelManager",
    "LabelError",
    "UNKNOWN_FAMILY_DISPLAY",
    "NO_OBFUSCATION_DISPLAY",
]

UNKNOWN_FAMILY_DISPLAY = "Unknown"
NO_OBFUSCATION_DISPLAY = "Not obfuscated"

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "labels.json"

_LUA_EXTENSIONS = (".lua", ".luau", ".lua.txt", ".txt")
_VERSION_LIKE = re.compile(r"^v?\d{1,3}(?:[.\-_]\d{1,3}){0,4}[a-z]?$", re.IGNORECASE)
_RELEASE_TAG = re.compile(r"^\d{4}q[1-4]$", re.IGNORECASE)
_CHANNEL_SUFFIX = re.compile(
    r"[-_. ](beta|alpha|dev|nightly|rc|preview|stable|release)$", re.IGNORECASE
)
_PATH_ESCAPE = re.compile(r"[\\/]{1,}")


class LabelError(ValueError):
    """Raised when a label cannot be mapped to the canonical registry."""


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def _squash(text: str) -> str:
    """Lowercase alphanumeric-only form used for alias comparison."""
    return re.sub(r"[^a-z0-9]", "", _strip_accents(text).lower())


def _squash_with_map(text: str) -> Tuple[str, List[int]]:
    """Return the alphanumeric-only squash of *text* plus a char index map."""
    squashed_chars: List[str] = []
    index_map: List[int] = []
    for idx, ch in enumerate(_strip_accents(text)):
        lowered = ch.lower()
        if lowered.isalnum() and lowered.isascii():
            squashed_chars.append(lowered)
            index_map.append(idx)
    return "".join(squashed_chars), index_map


def _split_components(raw: str) -> List[str]:
    raw = _strip_accents(str(raw)).strip()
    # Only treat a component as a path when it is a real filesystem-ish path;
    # separators inside brackets/parentheses are kept as version separators.
    parts = [p for p in re.split(r"[\\/]+|\s*>>\s*|\s*\|\|\s*", raw) if p.strip()]
    out: List[str] = []
    for part in parts:
        part = part.strip().strip("'\"` ")
        for ext in _LUA_EXTENSIONS:
            if part.lower().endswith(ext):
                part = part[: -len(ext)]
                break
        if part:
            out.append(part)
    return out


def _version_from_fragment(fragment: str) -> Optional[str]:
    """Turn ``v15,2``/``15_2``/``V3``/``0.248`` into a canonical bare version."""
    frag = fragment.strip().strip(".")
    if not frag:
        return None
    frag = frag.replace(",", ".")
    frag = re.sub(r"[_]+", ".", frag)
    frag = re.sub(r"-+", ".", frag)
    frag = re.sub(r"\.{2,}", ".", frag)
    if frag.lower().startswith("version"):
        frag = frag[len("version") :].lstrip("._- ")
    if frag[:1] in ("v", "V"):
        frag = frag[1:]
    frag = frag.strip("._- ")
    if not _VERSION_LIKE.match(frag):
        return None
    # Normalise leading zeros on numeric sections ("04" -> "4") but keep
    # meaningful release letters ("4.5A") and multi-part identifiers.
    sections = frag.split(".")
    normalised = []
    for section in sections:
        match = re.match(r"^(\d+)([a-zA-Z]?)$", section)
        if match:
            normalised.append(str(int(match.group(1))) + match.group(2).upper())
        else:
            normalised.append(section)
    return ".".join(normalised)


@dataclass(frozen=True)
class CanonicalLabel:
    """A label expressed exclusively in canonical vocabulary."""

    family_key: str
    family: str
    version: Optional[str] = None
    series: Optional[str] = None
    preset: Optional[str] = None
    channel: Optional[str] = None
    raw_label: str = ""
    source: Optional[str] = None
    ambiguous: bool = False
    issues: Tuple[str, ...] = ()
    is_negative: bool = False
    version_style: str = "v-prefix"

    # ------------------------------------------------------------------ display
    @property
    def version_display(self) -> Optional[str]:
        if not self.version:
            return None
        if not self.version_style or self.version_style == "none":
            return self.version
        prefix = "V" if self.version_style.startswith("V") else "v"
        return f"{prefix}{self.version}"

    @property
    def display_name(self) -> str:
        if self.is_negative:
            return NO_OBFUSCATION_DISPLAY
        if self.version_display:
            return f"{self.family} {self.version_display}"
        return self.family

    @property
    def class_key(self) -> str:
        """Stable internal class identifier used by the models."""
        return f"{self.family_key}::{self.version or 'unknown'}"

    @property
    def family_class_key(self) -> str:
        return self.family_key

    def with_source(self, source: Optional[str]) -> "CanonicalLabel":
        return replace(self, source=source)

    def to_dict(self) -> Dict[str, object]:
        return {
            "family_key": self.family_key,
            "family": self.family,
            "version": self.version,
            "display_name": self.display_name,
            "class_key": self.class_key,
            "series": self.series,
            "preset": self.preset,
            "channel": self.channel,
            "ambiguous": self.ambiguous,
            "issues": list(self.issues),
            "raw_label": self.raw_label,
            "source": self.source,
        }


class LabelManager:
    """Maps arbitrary dataset labels onto canonical obfuscator metadata."""

    def __init__(self, config: Dict[str, object]):
        self._config = copy.deepcopy(config)
        self._families: Dict[str, Dict[str, object]] = {}
        self._alias_index: Dict[str, str] = {}
        self._stopwords = {
            _squash(tok) for tok in self._config.get("version_token_stopwords", [])
        }
        self._channel_tokens = {
            _squash(tok) for tok in self._config.get("version_channel_tokens", [])
        }
        self._series_aliases = {
            _squash(k): str(v)
            for k, v in (self._config.get("version_series_aliases") or {}).items()
        }
        self._cache: Dict[str, CanonicalLabel] = {}
        for fam in self._config["families"]:
            key = str(fam["key"])
            self._families[key] = {
                "canonical": str(fam["canonical"]),
                "version_style": str(fam.get("version_style", "v-prefix")),
                "is_negative": bool(fam.get("is_negative", False)),
                "versions": {str(v) for v in (fam.get("versions") or [])},
                "notes": fam.get("notes", ""),
            }
            for alias in [fam.get("canonical", key), key, *fam.get("aliases", [])]:
                self._register_alias(str(alias), key)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, path: Optional[Path | str] = None) -> "LabelManager":
        config_path = Path(path) if path else DEFAULT_CONFIG_PATH
        with open(config_path, "r", encoding="utf-8") as handle:
            return cls(json.load(handle))

    @classmethod
    def from_dict(cls, config: Dict[str, object]) -> "LabelManager":
        return cls(config)

    @property
    def config(self) -> Dict[str, object]:
        return copy.deepcopy(self._config)

    def _register_alias(self, alias: str, family_key: str) -> None:
        squashed = _squash(alias)
        if not squashed:
            return
        existing = self._alias_index.get(squashed)
        if existing and existing != family_key:
            # Do not silently override an explicit alias: the first, most
            # specific registration wins and the conflict is visible in config.
            return
        self._alias_index[squashed] = family_key

    def add_alias(self, alias: str, family_key: str) -> None:
        """Register an extra dataset alias for an existing canonical family."""
        if family_key not in self._families:
            raise LabelError(f"unknown canonical family key: {family_key!r}")
        self._register_alias(alias, family_key)
        self._cache.clear()

    def add_family(
        self,
        key: str,
        canonical: str,
        aliases: Sequence[str] = (),
        version_style: str = "v-prefix",
        is_negative: bool = False,
    ) -> None:
        """Register a brand new obfuscator family at runtime (extension point)."""
        self._families[key] = {
            "canonical": canonical,
            "version_style": version_style,
            "is_negative": is_negative,
            "versions": set(),
            "notes": "registered at runtime",
        }
        for alias in {key, canonical, *aliases}:
            self._register_alias(str(alias), key)
        self._cache.clear()

    def register_version(self, family_key: str, version: str) -> str:
        """Register a canonical version string so reports can mark it as known."""
        if family_key not in self._families:
            raise LabelError(f"unknown canonical family key: {family_key!r}")
        canonical_version = _version_from_fragment(version)
        if canonical_version is None:
            raise LabelError(f"not a version-like value: {version!r}")
        self._families[family_key]["versions"].add(canonical_version)
        self._cache.clear()
        return canonical_version

    # ------------------------------------------------------------------- lookup
    def family_keys(self) -> List[str]:
        return sorted(self._families)

    def canonical_family(self, family_key: str) -> str:
        return self._families[family_key]["canonical"]

    def version_style(self, family_key: str) -> str:
        return self._families[family_key]["version_style"]

    def is_negative_family(self, family_key: str) -> bool:
        return bool(self._families[family_key]["is_negative"])

    def known_versions(self, family_key: str) -> List[str]:
        return sorted(self._families[family_key]["versions"])

    def display_name(self, family_key: Optional[str], version: Optional[str]) -> str:
        """Render a canonical display name from internal class identifiers."""
        if family_key is None:
            return UNKNOWN_FAMILY_DISPLAY
        if family_key not in self._families:
            return UNKNOWN_FAMILY_DISPLAY
        meta = self._families[family_key]
        if meta["is_negative"]:
            return NO_OBFUSCATION_DISPLAY
        canonical = meta["canonical"]
        if not version:
            return canonical
        candidate = replace(
            self._base_label(family_key),
            version=version,
            version_style=meta["version_style"],
        )
        return candidate.display_name

    # ------------------------------------------------------------------ parsing
    def parse(self, raw_label: str, source: Optional[str] = None) -> CanonicalLabel:
        """Parse an arbitrary dataset label/path into a canonical label."""
        key = f"{raw_label}|{source or ''}"
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        label = self._parse_uncached(str(raw_label), source)
        if len(self._cache) < 20000:
            self._cache[key] = label
        return label

    def _base_label(self, family_key: str) -> CanonicalLabel:
        meta = self._families[family_key]
        return CanonicalLabel(
            family_key=family_key,
            family=meta["canonical"],
            version_style=meta["version_style"],
            is_negative=bool(meta["is_negative"]),
        )

    def _parse_uncached(self, raw_label: str, source: Optional[str]) -> CanonicalLabel:
        cleaned = _PATH_ESCAPE.sub("/", raw_label).strip()
        components = _split_components(cleaned)

        issues: List[str] = []
        family_key: Optional[str] = None
        family_component_idx: Optional[int] = None
        matched_alias_span: Tuple[int, int] = (0, 0)

        # Longest-alias-wins so "ironbrew3" beats "ironbrew" and "luaobfuscator"
        # beats a hypothetical "lua" alias.
        best: Optional[Tuple[int, int, int]] = None  # (alias_len, component_idx, end)
        for idx, component in enumerate(components):
            squashed = _squash(component)
            if not squashed:
                continue
            for alias, candidate_key in self._alias_index.items():
                if squashed == alias:
                    span = (0, len(squashed))
                elif squashed.startswith(alias):
                    span = (0, len(alias))
                elif alias in squashed:
                    # e.g. "my-luraph-dump"
                    start = squashed.index(alias)
                    span = (start, start + len(alias))
                else:
                    continue
                score = (len(alias), -(idx), -span[0])
                if best is None or score > (best[0], -best[1], -best[2]):
                    best = (len(alias), idx, span[0])
                    family_key = candidate_key
                    family_component_idx = idx
                    matched_alias_span = span
        if family_key is None or family_component_idx is None:
            issues.append("unknown-family")
            label = CanonicalLabel(
                family_key="unknown",
                family=UNKNOWN_FAMILY_DISPLAY,
                version=None,
                raw_label=raw_label,
                source=source,
                ambiguous=True,
                issues=tuple(issues),
            )
            return label

        meta = self._families[family_key]
        base = self._base_label(family_key)
        preset: Optional[str] = None
        channel: Optional[str] = None
        series: Optional[str] = None
        _family_squashed = _squash(components[family_component_idx])
        for _alias, _candidate_key in self._alias_index.items():
            if (
                _candidate_key == family_key
                and len(_family_squashed) == len(_alias) + 1
                and _family_squashed.startswith(_alias)
                and _family_squashed[-1].isdigit()
            ):
                series = _family_squashed[-1]
                break

        # Text of the family component with the matched alias removed, e.g.
        # "luraph-v15.2" -> "-v15.2", "Luraph_15_2" -> "_15_2".
        component = components[family_component_idx]
        squashed_component, index_map = _squash_with_map(component)
        start, end = matched_alias_span
        original_end = index_map[end - 1] + 1 if 0 < end <= len(index_map) else 0
        remainder_component = component[original_end:]
        candidate_versions: List[str] = []

        def _consume(fragment: str) -> None:
            nonlocal preset, channel, series
            frag = fragment.strip("._- ")
            if not frag:
                return
            channel_match = _CHANNEL_SUFFIX.search(frag)
            if channel_match:
                channel = channel or channel_match.group(1).lower()
                frag = _CHANNEL_SUFFIX.sub("", frag)
            squashed_frag = _squash(frag)
            if squashed_frag in self._channel_tokens:
                channel = channel or squashed_frag
                return
            if squashed_frag in self._stopwords or _RELEASE_TAG.match(squashed_frag):
                if squashed_frag not in {"v", "version", "lua", "luau"}:
                    preset = preset or frag
                return
            version = _version_from_fragment(frag)
            if version:
                candidate_versions.append(version)
                return
            if squashed_frag in self._series_aliases:
                series = series or self._series_aliases[squashed_frag]

        if remainder_component:
            _consume(remainder_component)
        for idx, comp in enumerate(components):
            if idx == family_component_idx:
                continue
            if idx < family_component_idx and not _VERSION_LIKE.match(comp.replace(",", ".")):
                # Repository owner / organisation / dataset name: provenance only.
                continue
            _consume(comp)

        unique_versions = sorted(set(candidate_versions))
        version: Optional[str] = None
        if len(unique_versions) == 1:
            version = unique_versions[0]
        elif len(unique_versions) > 1:
            # Conflicting version fragments ("v14/v15") -> do not invent one.
            issues.append("conflicting-versions:" + ",".join(unique_versions))
            version = None
        elif preset or channel:
            issues.append("preset-label:" + (preset or channel or ""))
        else:
            issues.append("missing-version")

        if version is None and meta["versions"]:
            # Nothing to invent: family-level sample.
            pass

        if family_component_idx > 0:
            ignored = [c for c in components[:family_component_idx] if c]
            if ignored:
                issues.append("ignored-prefix:" + "/".join(ignored))

        label = CanonicalLabel(
            family_key=family_key,
            family=meta["canonical"],
            version=version,
            series=series,
            preset=preset,
            channel=channel,
            raw_label=raw_label,
            source=source,
            ambiguous=any(i.startswith(("unknown-family", "conflicting")) for i in issues),
            issues=tuple(issues),
            is_negative=bool(meta["is_negative"]),
            version_style=meta["version_style"],
        )
        return label

    # ---------------------------------------------------------- output helpers
    def format_detection(
        self,
        family_key: Optional[str],
        version: Optional[str],
        *,
        unknown_family: bool = False,
        no_obfuscation: bool = False,
    ) -> str:
        """Produce the canonical one-line detection headline."""
        if no_obfuscation:
            return "No known obfuscation detected"
        if unknown_family or family_key is None:
            return "Unknown obfuscator detected"
        if self.is_negative_family(family_key):
            return "No known obfuscation detected"
        name = self.display_name(family_key, version)
        return f"{name} detected"

    def assert_canonical(self, text: str) -> None:
        """Guard against dataset paths leaking into user-visible output."""
        if re.search(r"[\\/]", text):
            raise LabelError(f"non-canonical output (path separator): {text!r}")
        if re.search(r"\.(lua|luau|json|npz)\b", text, re.IGNORECASE):
            raise LabelError(f"non-canonical output (file name): {text!r}")
        if _squash(text) in self._alias_index:
            return
        for family_key, meta in self._families.items():
            canonical = str(meta["canonical"])
            if text == canonical or text.startswith(canonical + " ") or text.startswith(canonical):
                rest = text[len(canonical) :].strip()
                if not rest:
                    return
                if re.match(r"^(v|V)?\d", rest) or rest.startswith(("V", "v")):
                    return
        if text in {UNKNOWN_FAMILY_DISPLAY, NO_OBFUSCATION_DISPLAY}:
            return
        if text.endswith(("detected", "evidence", "obfuscation detected")):
            return
        raise LabelError(f"non-canonical output text: {text!r}")

    def export_mapping(self) -> Dict[str, object]:
        """Serialise the registry for model metadata / reports."""
        return {
            "schema_version": self._config.get("schema_version", 1),
            "families": {
                key: {
                    "canonical": meta["canonical"],
                    "version_style": meta["version_style"],
                    "is_negative": meta["is_negative"],
                    "known_versions": sorted(meta["versions"]),
                    "notes": meta["notes"],
                }
                for key, meta in sorted(self._families.items())
            },
            "aliases": dict(sorted(self._alias_index.items())),
            "version_stopwords": sorted(self._stopwords),
        }

    # ------------------------------------------------------------- consistency
    def label_from_class_key(self, class_key: str) -> CanonicalLabel:
        family_key, _, version = class_key.partition("::")
        if family_key not in self._families:
            raise LabelError(f"unknown family in class key: {class_key!r}")
        return replace(
            self._base_label(family_key),
            version=None if version in ("", "unknown") else version,
        )

    def ensure_consistency(self, labels: Iterable[CanonicalLabel]) -> None:
        """Sanity check used by the trainer before anything is fitted."""
        for label in labels:
            if label.family_key not in self._families:
                raise LabelError(f"label family not registered: {label.family_key!r}")
            if label.version is not None and _version_from_fragment(label.version) != label.version:
                raise LabelError(
                    f"version {label.version!r} is not in canonical form "
                    f"(family {label.family_key!r})"
                )
