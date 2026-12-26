"""Nothing the detector prints may reveal where a sample came from."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.label_manager import LabelManager
from src.output import scrub_paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "text",
    [
        "terrorlua/luraph/v15,2/0dc6c0f61cb0fac7.lua",
        "datasets/raw/terrorlua/luraph/v15,2/sample.lua",
        "/tmp/corpus/terrorlua/MoonSec/V3/abc.lua",
        "obfuscator-samples/77fuscator/0.5.0/x.lua",
        "C:\\corpus\\terrorlua\\Luraph\\v15.2\\x.lua",
    ],
)
def test_scrub_paths_removes_provenance(text: str):
    scrubbed = scrub_paths(text)
    lowered = scrubbed.lower()
    for fragment in ("terrorlua", "obfuscator-samples", "datasets/", "/tmp/corpus", "corpus\\"):
        assert fragment not in lowered


def test_scrub_paths_keeps_plain_filenames():
    assert scrub_paths("example.lua") == "example.lua"
    assert scrub_paths("Luraph v15.2 detected") == "Luraph v15.2 detected"


def test_label_manager_never_returns_a_path(labels: LabelManager):
    for raw in (
        "terrorlua/luraph/v15,2",
        "datasets/raw/terrorlua/MoonSec/V3",
        "/tmp/corpus/terrorlua/PSU/v4.5A",
    ):
        label = labels.parse(raw)
        assert "/" not in label.display_name
        assert "\\" not in label.display_name
        labels.assert_canonical(label.display_name)


def test_declared_evidence_never_leaks_paths(labels: LabelManager):
    from src.label_evidence import extract_declared_evidence

    text = (
        "-- This file was protected using Luraph Obfuscator v15.2 [https://lura.ph/]\n"
        "-- downloaded from terrorlua/obfuscator-samples/Luraph/v15,2\n"
        "local a = 1\n"
    )
    evidence = extract_declared_evidence(text, labels)
    assert evidence.family_key == "luraph"
    assert evidence.version == "15.2"
    payload = f"{evidence.snippet} {evidence.pattern}"
    assert "terrorlua" not in payload.lower()
    assert "obfuscator-samples" not in payload.lower()
