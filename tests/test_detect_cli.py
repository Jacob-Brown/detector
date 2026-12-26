"""The detection CLI: canonical output, JSON schema, folder mode, error paths."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
SCRIPT = PROJECT_ROOT / "detect.py"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "model_metadata.json").exists(),
    reason="trained models are not present",
)

FORBIDDEN_FRAGMENTS = ("terrorlua", "obfuscator-samples", "datasets/", "disrobe", "core_scripts", "/tmp/corpus")


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_json_output_is_canonical(tmp_path: Path):
    sample = tmp_path / "sample.lua"
    body = "\n".join(
        [f"local v{index}={{a={index},b={index * 2}}}" for index in range(80)]
        + [
            "local t={}",
            "for i=1,200 do t[i]=(v[i%80].a+v[i%80].b)*i end",
            "return t",
        ]
    )
    sample.write_text(body, encoding="utf-8")
    result = run_cli(str(sample), "--json", "--model-dir", str(MODEL_DIR))
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)

    for field in ("file", "detected", "obfuscator", "version", "display_name", "confidence"):
        assert field in payload, field
    assert isinstance(payload["detected"], bool)
    assert 0.0 <= payload["confidence"] <= 1.0
    display = payload["display_name"]
    lowered = display.lower()
    for fragment in FORBIDDEN_FRAGMENTS:
        assert fragment not in lowered, display
    assert "/" not in display
    if payload["detected"]:
        assert payload["obfuscator"] and payload["obfuscator"] != "unknown"
    # Probability maps are canonical too.
    for key in payload.get("family_probabilities", {}):
        for fragment in FORBIDDEN_FRAGMENTS:
            assert fragment not in key.lower()


def test_text_output_uses_the_confidence_format(tmp_path: Path):
    sample = tmp_path / "sample.lua"
    sample.write_text("\n".join(f"local x{index} = {index}" for index in range(60)), encoding="utf-8")
    result = run_cli(str(sample), "--model-dir", str(MODEL_DIR))
    assert result.returncode == 0, result.stderr
    assert "LUAU OBFUSCATOR DETECTOR" in result.stdout
    assert "Confidence:" in result.stdout or "Insufficient evidence" in result.stdout
    for fragment in FORBIDDEN_FRAGMENTS:
        assert fragment not in result.stdout.lower()


def test_folder_mode_reports_every_file(tmp_path: Path):
    for index in range(3):
        (tmp_path / f"file_{index}.lua").write_text(
            "\n".join(f"local a{line} = {line} * {index}" for line in range(40)), encoding="utf-8"
        )
    (tmp_path / "notes.md").write_text("not lua", encoding="utf-8")
    result = run_cli(str(tmp_path), "--json", "--model-dir", str(MODEL_DIR))
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert len(payload["files"]) == 3
    for item in payload["files"]:
        assert "display_name" in item and "confidence" in item


def test_recursive_folder_mode(tmp_path: Path):
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    (nested / "deep.lua").write_text("local x = 1\nreturn x\n", encoding="utf-8")
    shallow = run_cli(str(tmp_path), "--json", "--model-dir", str(MODEL_DIR))
    assert json.loads(shallow.stdout)["files"] == []
    deep = run_cli(str(tmp_path), "--json", "--recursive", "--model-dir", str(MODEL_DIR))
    assert len(json.loads(deep.stdout)["files"]) == 1


def test_missing_file_is_a_clean_error(tmp_path: Path):
    result = run_cli(str(tmp_path / "nope.lua"), "--model-dir", str(MODEL_DIR))
    assert result.returncode != 0
    assert "Traceback" not in result.stderr


def test_untrained_model_directory_explains_what_to_do(tmp_path: Path):
    sample = tmp_path / "sample.lua"
    sample.write_text("local x = 1\nreturn x\n", encoding="utf-8")
    result = run_cli(str(sample), "--model-dir", str(tmp_path / "empty_models"))
    assert result.returncode != 0
    combined = (result.stdout + result.stderr).lower()
    assert "train" in combined
    assert "train.py" in combined
    assert "Traceback" not in result.stderr


def test_empty_file_does_not_crash(tmp_path: Path):
    empty = tmp_path / "empty.lua"
    empty.write_text("", encoding="utf-8")
    result = run_cli(str(empty), "--json", "--model-dir", str(MODEL_DIR))
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["detected"] is False
