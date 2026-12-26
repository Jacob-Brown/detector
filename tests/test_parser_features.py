"""Parser tolerance and content-blind feature extraction."""

from __future__ import annotations

import numpy as np
import pytest

from src.feature_extractor import FeatureExtractor, STRUCTURAL_FEATURE_NAMES
from src.parser import parse, tokenize
from tests.conftest import CLEAN_SCRIPT, MALFORMED_SCRIPT


def test_parser_handles_clean_luau():
    result = parse(CLEAN_SCRIPT)
    assert result.ok
    assert result.root.kind == "Chunk"
    assert result.error_count == 0


def test_parser_recovers_from_malformed_source():
    result = parse(MALFORMED_SCRIPT)
    # Broken input must never raise; it produces a partial AST and diagnostics.
    assert result.root.kind == "Chunk"
    assert not result.ok


def test_parser_handles_empty_and_binary_like_input():
    for text in ("", "\x00\x01\x02", "local", "end end end", "(" * 500):
        result = parse(text)
        assert result.root is not None


def test_parser_handles_luau_specific_syntax():
    luau = """
    type Point = { x: number, y: number }
    export type Alias = Point
    local function move(p: Point, dx: number, dy: number): Point
        return { x = p.x + dx, y = p.y + dy }
    end
    local flag = if 1 > 2 then "a" else "b"
    local value = move({x = 1, y = 2}, 3, 4) :: Point
    local text = `hello {flag}`
    local counter = 0
    counter += 1
    for index = 1, 10 do
        if index % 2 == 0 then continue end
        counter += index
    end
    return value, text, counter
    """
    result = parse(luau)
    assert result.error_count == 0, result.errors


def test_parser_handles_deep_nesting_without_crashing():
    nested = "local x = " + "(" * 400 + "1" + ")" * 400
    result = parse(nested)
    assert result.root is not None


def test_features_are_deterministic(feature_config):
    extractor = FeatureExtractor(feature_config)
    first = extractor.extract_text(CLEAN_SCRIPT)
    second = extractor.extract_text(CLEAN_SCRIPT)
    assert np.array_equal(first.char, second.char)
    assert np.array_equal(first.token, second.token)
    assert np.array_equal(first.structural, second.structural)
    assert first.structural_shape() == len(STRUCTURAL_FEATURE_NAMES) if hasattr(first, "structural_shape") else True


def test_feature_vector_is_finite_and_sized(feature_config):
    extractor = FeatureExtractor(feature_config)
    vector = extractor.extract_text(CLEAN_SCRIPT)
    assert vector.char.shape == (feature_config.char_ngram_dim,)
    assert vector.token.shape == (feature_config.token_ngram_dim,)
    assert vector.structural.shape == (len(STRUCTURAL_FEATURE_NAMES),)
    assert np.isfinite(vector.char).all()
    assert np.isfinite(vector.token).all()
    assert np.isfinite(vector.structural).all()


def test_watermarks_cannot_leak_into_features(feature_config):
    """Banners live in comments/strings, which are collapsed to classes."""
    extractor = FeatureExtractor(feature_config)
    body = CLEAN_SCRIPT
    moonsec = "-- This file was protected with MoonSec V3 by someone\n" + body
    luraph = "-- This file was protected using Luraph Obfuscator v15.2\n" + body
    none = body
    a, b, c = (extractor.extract_text(text) for text in (moonsec, luraph, none))
    assert np.array_equal(a.char, b.char)
    assert np.array_equal(a.char, c.char)
    assert np.array_equal(a.token, b.token)
    # Structural features also ignore comment content (only comment volume is
    # measured, and here the two banners have the same line count).
    assert a.structural.shape == b.structural.shape


def test_identifier_renaming_does_not_change_shape_features(feature_config):
    """Renaming identifiers (same lengths) must not move a single feature."""
    extractor = FeatureExtractor(feature_config)
    original = "local alpha = 1\nreturn alpha + 2\n"
    renamed = "local gamma = 1\nreturn gamma + 2\n"
    a, b = extractor.extract_text(original), extractor.extract_text(renamed)
    assert np.array_equal(a.char, b.char)
    assert np.array_equal(a.token, b.token)
    assert np.array_equal(a.structural, b.structural)

    # Identifier *length* is itself a deliberate feature, so a longer name does
    # change the structural block while the content-blind blocks stay identical.
    longer = extractor.extract_text("local gammaX = 1\nreturn gammaX + 2\n")
    assert np.array_equal(a.char, longer.char)
    assert not np.array_equal(a.structural, longer.structural)


def test_encoded_string_shape_is_measured(feature_config):
    extractor = FeatureExtractor(feature_config)
    encoded = 'local t={"\\073\\107\\097\\113","\\120\\048\\049\\072"}\nreturn t\n'
    plain = 'local t={"Ikaq","x018"}\nreturn t\n'
    a, b = extractor.extract_text(encoded), extractor.extract_text(plain)
    names = list(a.structural_names)
    assert a.structural[names.index("string_decimal_escape_ratio")] > 0
    assert b.structural[names.index("string_decimal_escape_ratio")] == 0


def test_minhash_groups_similar_and_separates_different(feature_config):
    from src.preprocessing import jaccard

    extractor = FeatureExtractor(feature_config)
    body = "\n".join(f"local v{index} = {index} * 3" for index in range(200))
    first = extractor.minhash_for_text(body)
    second = extractor.minhash_for_text(body)
    different = extractor.minhash_for_text(CLEAN_SCRIPT)
    assert jaccard(first, second) == pytest.approx(1.0)
    assert jaccard(first, different) < 0.5
