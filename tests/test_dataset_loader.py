"""Dataset discovery, provenance, label validation and cache behaviour."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.dataset_loader import DatasetLoader
from src.feature_cache import FeatureCache, extractor_signature
from src.feature_extractor import FeatureExtractor
from src.label_manager import LabelManager
from tests.conftest import CLEAN_SCRIPT, write_sample


def _lua_body(marker: str) -> str:
    return (
        f"-- {marker}\n"
        "local x = 1\n"
        "local y = x * 2\n"
        "local function f(a, b) return a + b + y end\n"
        "return f(x, y)\n"
    )


def test_canonical_layout_is_discovered(tmp_path: Path, labels: LabelManager):
    write_sample(tmp_path / "luraph" / "v15.2", "a.lua", _lua_body("protected using Luraph Obfuscator v15.2"))
    write_sample(tmp_path / "moonsec" / "v3", "b.lua", _lua_body("protected with MoonSec V3"))
    loader = DatasetLoader(labels)
    samples = list(loader.scan([tmp_path]))
    assert len(samples) == 2
    names = sorted(sample.label.display_name for sample in samples)
    assert names == ["Luraph v15.2", "MoonSec V3"]
    assert all("/" not in name for name in names)
    # Provenance is tracked separately from the label.
    assert samples[0].provenance["raw_label"]
    assert samples[0].source.kind == "local"


def test_irregular_repository_layout_is_discovered(tmp_path: Path, labels: LabelManager):
    write_sample(
        tmp_path / "terrorlua" / "luraph" / "v15,2",
        "sample_001.lua",
        _lua_body("Luraph Obfuscator v15.2"),
    )
    write_sample(tmp_path / "samples" / "Luraph_15_2", "sample.lua", _lua_body("Luraph Obfuscator v15.2"))
    write_sample(tmp_path / "luraph-v15.2", "sample.lua", _lua_body("Luraph Obfuscator v15.2"))
    loader = DatasetLoader(labels)
    samples = list(loader.scan([tmp_path]))
    assert len(samples) == 3
    for sample in samples:
        assert sample.label.display_name == "Luraph v15.2"
        assert "terrorlua" not in sample.label.display_name


def test_metadata_sidecar_overrides_directory(tmp_path: Path, labels: LabelManager):
    write_sample(tmp_path / "mystery" / "batch", "sample.lua", _lua_body("MoonSec V3"))
    (tmp_path / "metadata.json").write_text(
        json.dumps([{"path": "mystery/batch/sample.lua", "label": "moonsec/v3"}]), encoding="utf-8"
    )
    loader = DatasetLoader(labels)
    samples = list(loader.scan([tmp_path]))
    assert len(samples) == 1
    assert samples[0].label.display_name == "MoonSec V3"


def test_csv_and_jsonl_metadata_are_supported(tmp_path: Path, labels: LabelManager):
    write_sample(tmp_path / "batch_a", "one.lua", _lua_body("IronBrew"))
    write_sample(tmp_path / "batch_a", "two.lua", _lua_body("IronBrew"))
    (tmp_path / "batch_a" / "labels.csv").write_text(
        "path,label\none.lua,ironbrew/2\ntwo.lua,ironbrew/3\n", encoding="utf-8"
    )
    loader = DatasetLoader(labels)
    samples = {sample.rel_path: sample.label.display_name for sample in loader.scan([tmp_path])}
    assert samples == {"batch_a/one.lua": "IronBrew v2", "batch_a/two.lua": "IronBrew v3"}


def test_unreadable_and_binary_samples_are_skipped(tmp_path: Path, labels: LabelManager):
    write_sample(tmp_path / "luraph" / "v15", "good.lua", _lua_body("Luraph"))
    (tmp_path / "luraph" / "v15" / "binary.lua").write_bytes(b"\x00\x01\x02\x03" * 100)
    (tmp_path / "luraph" / "v15" / "tiny.lua").write_text("x", encoding="utf-8")
    loader = DatasetLoader(labels)
    samples = list(loader.scan([tmp_path]))
    assert len(samples) == 1
    assert samples[0].path.name == "good.lua"
    assert any("size-out-of-range" in str(item.get("reason", "")) for item in loader.rejected)


def test_label_conflicts_are_flagged_and_rejected(tmp_path: Path, labels: LabelManager):
    # Path claims MoonSec, content declares Luraph -> mislabelled sample.
    write_sample(tmp_path / "moonsec" / "v3", "liar.lua", _lua_body("protected using Luraph Obfuscator v15.2"))
    loader = DatasetLoader(labels)
    samples = list(loader.scan([tmp_path]))
    assert len(samples) == 1
    validation = loader.validate(samples[0])
    assert not validation.accepted
    assert "label-conflict" in validation.reason


def test_clean_samples_are_not_treated_as_obfuscated(tmp_path: Path, labels: LabelManager):
    write_sample(tmp_path / "none" / "source", "clean.lua", CLEAN_SCRIPT)
    loader = DatasetLoader(labels)
    samples = list(loader.scan([tmp_path]))
    assert len(samples) == 1
    validation = loader.validate(samples[0])
    assert validation.accepted
    assert samples[0].label.is_negative
    assert samples[0].label.display_name == "Not obfuscated"


def test_unknown_family_is_rejected_not_invented(tmp_path: Path, labels: LabelManager):
    write_sample(tmp_path / "totally-unknown-tool" / "1.0", "x.lua", _lua_body("mystery"))
    loader = DatasetLoader(labels)
    samples = list(loader.scan([tmp_path]))
    assert samples == []
    assert any("unknown-family" in str(item.get("reason", "")) for item in loader.rejected)


def test_feature_cache_is_incremental(tmp_path: Path, feature_config, labels):
    cache = FeatureCache(tmp_path / "cache.sqlite", feature_config)
    extractor = FeatureExtractor(feature_config)
    vector = extractor.extract_text(CLEAN_SCRIPT)
    from src.feature_cache import CachedFeatures

    cached = CachedFeatures.from_vector(vector, vector.minhash)
    assert cache.get("deadbeef") is None
    cache.put("deadbeef", cached)
    restored = cache.get("deadbeef")
    assert restored is not None
    assert np.allclose(restored.char, vector.char)
    assert np.allclose(restored.structural, vector.structural)
    assert cache.stats()["rows_current_pipeline"] == 1

    # A different extractor configuration must not read the old rows.
    other_config = type(feature_config)()
    other_config.char_ngram_dim = 512
    other_cache = FeatureCache(tmp_path / "cache.sqlite", other_config)
    assert extractor_signature(other_config) != extractor_signature(feature_config)
    assert other_cache.get("deadbeef") is None
    assert other_cache.purge_stale() >= 1
