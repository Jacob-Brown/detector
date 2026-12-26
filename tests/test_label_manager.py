"""Canonical naming is the most safety-critical piece of the project."""

from __future__ import annotations

import pytest

from src.label_manager import LabelError, LabelManager


def test_dataset_path_variants_collapse_to_one_canonical_name(labels: LabelManager):
    variants = [
        "terrorlua/luraph/v15,2/sample_001.lua",
        "Luraph_15_2",
        "luraph-v15.2",
        "luraph/v15.2",
        "datasets/raw/luraph/v15.2",
        "some-owner/some-repo/luraph/v15,2/anything.lua",
        "LU RAPH/v15,2",
    ]
    for variant in variants:
        label = labels.parse(variant)
        assert label.display_name == "Luraph v15.2", variant
        assert label.family_key == "luraph"
        assert label.version == "15.2"


def test_repository_owner_never_becomes_display_name(labels: LabelManager):
    label = labels.parse("terrorlua/luraph/v15,2/sample.lua")
    assert "terrorlua" not in label.display_name
    assert "/" not in label.display_name
    assert label.display_name.lower() != "terrorlua"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("moonsec/v3", "MoonSec V3"),
        ("moonsec-v3", "MoonSec V3"),
        ("MoonSec/V2/x.lua", "MoonSec V2"),
        ("ironbrew/2", "IronBrew v2"),
        ("ironbrew/3", "IronBrew v3"),
        ("Ironbrew3/v0.248/x.lua", "IronBrew v0.248"),
        ("PSU/v4.5A/x.lua", "PSU v4.5A"),
        ("MoonVeil/2.0.12-beta/x.lua", "MoonVeil v2.0.12"),
        ("77fuscator/0.5.0/x.lua", "77fuscator v0.5.0"),
        ("SynapseXen/v1.1.2/x.lua", "SynapseXen v1.1.2"),
        ("Luraph/v14", "Luraph v14"),
    ],
)
def test_versions_are_normalised(labels: LabelManager, raw: str, expected: str):
    assert labels.parse(raw).display_name == expected


def test_preset_labels_never_invent_a_version(labels: LabelManager):
    for raw in ("prometheus/roblox", "Prometheus/Medium", "LuaObfuscator/ChaoticGood", "Hercules/Medium"):
        label = labels.parse(raw)
        assert label.version is None
        assert "V" not in label.display_name.split()[0]
        assert label.display_name in {"Prometheus", "LuaObfuscator", "Hercules"}
    assert labels.parse("prometheus/roblox").preset is not None


def test_conflicting_version_fragments_are_not_resolved(labels: LabelManager):
    label = labels.parse("luraph/v14/v15")
    assert label.version is None
    assert label.ambiguous
    assert any(issue.startswith("conflicting-versions") for issue in label.issues)


def test_unknown_family_is_unknown_and_not_a_path(labels: LabelManager):
    label = labels.parse("random-owner/unknown-obf/1.2.3/x.lua")
    assert label.family_key == "unknown"
    assert label.display_name == "Unknown"
    assert "/" not in label.display_name


def test_display_and_detection_formatting(labels: LabelManager):
    assert labels.display_name("luraph", "15.2") == "Luraph v15.2"
    assert labels.display_name("moonsec", "3") == "MoonSec V3"
    assert labels.display_name("luraph", None) == "Luraph"
    assert labels.format_detection("luraph", "15.2") == "Luraph v15.2 detected"
    assert labels.format_detection("luraph", None) == "Luraph detected"
    assert labels.format_detection(None, None, unknown_family=True) == "Unknown obfuscator detected"
    assert labels.format_detection("none", None, no_obfuscation=True) == "No known obfuscation detected"


def test_assert_canonical_rejects_dataset_paths(labels: LabelManager):
    for canonical in ("Luraph v15.2", "Luraph", "MoonSec V3", "Not obfuscated", "Unknown obfuscator detected"):
        labels.assert_canonical(canonical)
    for leak in ("terrorlua/luraph/v15,2", "luraph/v15,2", "sample_001.lua"):
        with pytest.raises(LabelError):
            labels.assert_canonical(leak)


def test_new_aliases_and_versions_can_be_registered():
    manager = LabelManager.load()
    manager.add_family("acme", "AcmeObf", aliases=["acme-obfuscator", "ao"])
    manager.register_version("acme", "1.4")
    label = manager.parse("vendor-x/acme-obfuscator/1.4/sample.lua")
    assert label.display_name == "AcmeObf v1.4"
    assert label.family_key == "acme"


def test_registry_export_is_serialisable(labels: LabelManager):
    payload = labels.export_mapping()
    assert "families" in payload and "aliases" in payload
    assert payload["families"]["luraph"]["canonical"] == "Luraph"
    # Registry keys must be canonical names, not aliases or paths.
    for meta in payload["families"].values():
        assert "/" not in meta["canonical"]


def test_class_keys_round_trip(labels: LabelManager):
    label = labels.parse("luraph/v15.2")
    assert label.class_key == "luraph::15.2"
    assert labels.label_from_class_key(label.class_key).display_name == "Luraph v15.2"
    assert labels.label_from_class_key("luraph::unknown").display_name == "Luraph"
