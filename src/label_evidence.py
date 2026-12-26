"""Evidence extraction used *only* to validate dataset labels.

Obfuscators usually stamp a banner into the generated file::

    -- This file was protected using Luraph Obfuscator v15.2 [https://lura.ph/]
    --ironbrew3:tm:, v0.248
    ([[This file was protected with MoonSec V3]]):gsub(...)
    _x="This file was obfuscated using PSU Obfuscator 4.5.A"

This module reads those banners to answer one question: *does the sample's own
content agree with the label its directory claims?*  The answer is recorded as
dataset provenance/quality metadata.

It is deliberately **not** part of feature extraction or inference: the model
never sees literal text (identifiers and strings are collapsed to classes), so a
prediction can never be produced by string matching against these banners.  The
detection CLI reports nothing from this module for an unseen file except a
provenance note in verbose mode.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from .label_manager import LabelManager, _squash

__all__ = ["DeclaredEvidence", "extract_declared_evidence"]

#: Phrases obfuscators prepend to their output.  Kept generic on purpose: these
#: are *evidence* patterns, not detection rules.
_BANNER_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"protected\s+(?:using|with|by)\s+(?P<name>[A-Za-z0-9_.\- ]{2,40}?)(?:\s+Obfuscator)?\s*(?:v|V)?(?P<version>\d[\w.]*)?", re.I),
    re.compile(r"obfuscated\s+(?:using|with|by)\s+(?P<name>[A-Za-z0-9_.\- ]{2,40}?)(?:\s+Obfuscator)?\s*(?:v|V)?(?P<version>\d[\w.]*)?", re.I),
    re.compile(r"generated\s+(?:using|with|by)\s+(?:the\s+)?(?P<name>[A-Za-z0-9_.\- ]{2,40}?)(?:\s+Obfuscator)?\s*(?:v|V)?(?P<version>\d[\w.]*)?", re.I),
    re.compile(r"(?P<name>[A-Za-z0-9_]+):tm:\s*,?\s*(?:v|V)?(?P<version>\d[\w.]*)?", re.I),
    re.compile(r"(?P<name>77fuscator)\s*(?P<version>\d[\w.]*)", re.I),
    re.compile(r"Synapse\s*Xen\s*(?:v|V)?(?P<version>\d[\w.]*)", re.I),
    re.compile(r"MoonSec\s*(?P<version>V\d[\w.]*)", re.I),
    re.compile(r"(?P<name>Luraph)\s*(?:Obfuscator)?\s*(?:v|V)?(?P<version>\d[\w.]*)", re.I),
)

_HEAD_BYTES = 8192


@dataclass
class DeclaredEvidence:
    family_key: Optional[str]
    version: Optional[str]
    snippet: str
    pattern: str
    ambiguous: bool = False

    @property
    def found(self) -> bool:
        return self.family_key is not None


def _head(text: str) -> str:
    return text[:_HEAD_BYTES]


def extract_declared_evidence(
    text: str, label_manager: LabelManager
) -> DeclaredEvidence:
    """Return the obfuscator/version declared inside the file itself, if any."""
    head = _head(text)
    candidates: List[Tuple[str, Optional[str], str, str]] = []
    for pattern in _BANNER_PATTERNS:
        for match in pattern.finditer(head):
            name = match.groupdict().get("name") or ""
            version = match.groupdict().get("version")
            family_key = _family_from_text(name, label_manager)
            if family_key is None:
                continue
            snippet = match.group(0).strip()[:120]
            candidates.append((family_key, version, snippet, pattern.pattern[:40]))
    if not candidates:
        # Fall back to a bare brand mention anywhere in the head (no version).
        squashed_head = _squash(head)
        for family_key in label_manager.family_keys():
            canonical = _squash(label_manager.canonical_family(family_key))
            if len(canonical) >= 4 and canonical in squashed_head:
                candidates.append((family_key, None, canonical, "brand-mention"))
    if not candidates:
        return DeclaredEvidence(None, None, "", "")
    family_votes = {candidate[0] for candidate in candidates}
    ambiguous = len(family_votes) > 1
    family_key, version, snippet, pattern = candidates[0]
    if version:
        version = _normalise_version(version)
    return DeclaredEvidence(family_key, version, snippet, pattern, ambiguous)


def _normalise_version(version: str) -> str:
    cleaned = version.strip().strip(".,;:)]}").lower()
    cleaned = cleaned[1:] if cleaned.startswith("v") else cleaned
    cleaned = re.sub(r"[_,]", ".", cleaned)
    return cleaned


def _family_from_text(name: str, label_manager: LabelManager) -> Optional[str]:
    squashed = _squash(name)
    if not squashed:
        return None
    # Longest alias match wins (ironbrew3 -> ironbrew, luaobfuscator -> luaobfuscator).
    best: Optional[Tuple[int, str]] = None
    for family_key in label_manager.family_keys():
        for alias in _family_aliases(family_key, label_manager):
            if alias and alias in squashed:
                if best is None or len(alias) > best[0]:
                    best = (len(alias), family_key)
    return best[1] if best else None


def _family_aliases(family_key: str, label_manager: LabelManager) -> Iterable[str]:
    canonical = label_manager.canonical_family(family_key)
    yield _squash(canonical)
    yield _squash(family_key)
    mapping = label_manager.export_mapping().get("aliases", {})
    for alias, key in mapping.items():
        if key == family_key:
            yield alias
