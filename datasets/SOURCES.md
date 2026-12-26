# Corpus provenance

The detector is trained on labelled samples that come from public collections of
obfuscator output plus plain open-source Luau as negatives. **No corpus content is
committed to this repository** (`datasets/raw/`, `datasets/processed/` are
ignored); this file records what was used and where it came from so a training run
can be reproduced.

Place datasets here as:

```
datasets/raw/<family>/<version>/*.lua        # obfuscated samples
datasets/raw/none/source/*.lua               # clean Luau (negatives)
```

## Sources used

| Source | What it provides | Notes |
| --- | --- | --- |
| [`terrorlua/obfuscator-samples`](https://github.com/terrorlua/obfuscator-samples) | Labelled samples of many obfuscators, organised as `<Obfuscator>/<Version>/<hash>.lua` | Community sample dump (≈4 GB, tens of thousands of `.lua`). Labels are explicit in the directory structure and corroborated by in-file banners. The repository declares no license file; treat the samples as "for research/analysis" and check with the author before redistributing. |
| [`1-3-7/disrobe`](https://github.com/1-3-7/disrobe) — `corpus/lua` | Provenance-documented samples with per-family `MANIFEST.toml` (obfuscator, version, upstream tool, license) | Small, hand-curated. Note: its MoonSec entries are *synthetic* — they are not used as real MoonSec samples. |
| [`Roblox/Core-Scripts`](https://github.com/Roblox/Core-Scripts) | Real, unobfuscated Roblox Luau (Apache-2.0) | Negatives (`none/source`). |
| Real tool output collected per family | e.g. [`sametEXE1/MoonDumper`](https://github.com/sametEXE1/MoonDumper) `v3/input.lua` for MoonSec V3, and Luraph v15 outputs from public deobfuscator repositories | Only outputs actually protected by the tool are used; deobfuscated files are **not** counted as positives. |

## Rules applied when importing

1. **Never fabricate samples.** No synthetic obfuscation, no transforming clean
   code into "obfuscated" training data, no duplication to inflate class counts.
2. **Labels must be corroborated.** A sample whose directory says one obfuscator
   but whose in-file banner says another is rejected (`label-conflict`) rather
   than trained on. Samples with no corroborating evidence are still used, but
   their count is reported separately in `reports/training_report.md`
   ("verified labels" vs. "unverified labels").
3. **Plain Lua / Luau is a negative, not an obfuscator.** Minified-but-clean code
   belongs in `none/`.
4. **Near-duplicates never leak across splits.** MinHash/LSH clusters are assigned
   to a single split, so the reported accuracy is not inflated by variants of the
   same script appearing in both train and test.
5. **Obfuscator source code is not sample data.** Upstream tool sources are never
   trained on.

## Licensing reminder

Each source keeps its own license. Obfuscated sample dumps frequently have no
explicit license; keep them out of this repository and out of release artifacts,
and consult the upstream maintainers before redistributing corpus files.
