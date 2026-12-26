"""Shared pytest fixtures.

These fixtures generate *synthetic* Lua programs purely to exercise the plumbing
(parser, featuriser, trainer, ONNX round-trip).  They are test inputs, never
training data for the shipped models.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DetectorConfig, FeatureConfig  # noqa: E402
from src.label_manager import LabelManager  # noqa: E402

CLEAN_SCRIPT = """\
-- A perfectly ordinary Luau module
local Module = {}
Module.__index = Module

function Module.new(config)
    local self = setmetatable({}, Module)
    self.config = config or {}
    self.items = {}
    return self
end

function Module:add(item)
    table.insert(self.items, item)
    return #self.items
end

function Module:each(callback)
    for index, item in ipairs(self.items) do
        callback(index, item)
    end
end

return Module
"""

MALFORMED_SCRIPT = """\
local x = = = 1
function broken(a, b
    if x then
        return ((((((
end
"""


@pytest.fixture(scope="session")
def labels() -> LabelManager:
    return LabelManager.load()


@pytest.fixture()
def feature_config() -> FeatureConfig:
    # Smaller blocks keep the tests fast while exercising the same code paths.
    config = FeatureConfig()
    config.char_ngram_dim = 256
    config.token_ngram_dim = 256
    config.max_lex_bytes = 64 * 1024
    config.max_parse_bytes = 64 * 1024
    config.max_sequence = 8000
    return config


@pytest.fixture()
def detector_config(tmp_path: Path, feature_config: FeatureConfig) -> DetectorConfig:
    config = DetectorConfig()
    config.features = feature_config
    config.paths.cache = tmp_path / "cache"
    config.paths.models = tmp_path / "models"
    config.paths.reports = tmp_path / "reports"
    config.paths.datasets_raw = tmp_path / "raw"
    config.paths.datasets_processed = tmp_path / "processed"
    config.paths.ensure()
    config.training.max_samples_per_class = 30
    config.training.boost_rounds = 60
    config.training.min_samples_per_version_class = 5
    return config


@pytest.fixture()
def model_dir() -> Path:
    return PROJECT_ROOT / "models"


@pytest.fixture()
def trained_models_available(model_dir: Path) -> bool:
    return (model_dir / "model_metadata.json").exists() and all(
        (model_dir / name).exists()
        for name in ("detector.onnx", "family_classifier.onnx", "version_classifier.onnx")
    )


def write_sample(directory: Path, name: str, content: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(content, encoding="utf-8")
    return path
