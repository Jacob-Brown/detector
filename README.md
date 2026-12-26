# Luau Obfuscator Detector

Identifies **which obfuscator** protected a Roblox Luau script — and **which exact
version** — using machine learning. Output uses canonical, human names only:

```
Luraph v15.2 detected

Confidence: 98.7%
```

No signature lists, no string matching, no filename guessing: the detector reads
the *structure* of the code (AST shape, control flow, dispatch loops, encoded
string density, identifier statistics) plus hashed character/token n-grams, and
serves a small ONNX ensemble on the CPU via ONNX Runtime.

---

## What it is not

* Not a lookup table of obfuscator banners. Comments and string literals are
  collapsed to structural classes before any feature is computed, so a banner
  cannot be used as a shortcut by the model (and a banner cannot be *removed* to
  dodge detection either).
* Not a dataset-path printer. Labels come from a central registry
  (`src/label_manager.py`); a directory such as `datasets/raw/terrorlua/luraph/v15,2/`
  is resolved to `Luraph v15.2` and the path never reaches terminal output, JSON,
  logs or reports.
* Not a "guess anyway" tool. When the evidence is weak the detector says
  `Unknown obfuscator detected` (with the reason in `--verbose`) or reports the
  obfuscator **without** a version instead of inventing one.

---

## How it works

```
Luau source
   │
   ├─ lexer + error-tolerant Luau parser         src/parser.py
   ├─ content-blind class stream                 src/preprocessing.py
   ├─ feature blocks                             src/feature_extractor.py
   │     • char    2048-d hashed char n-grams (n = 3..5) over structural classes
   │     • token   2048-d hashed token-class n-grams (n = 1..3)
   │     • struct   243-d named structural/AST features
   │     • MinHash 64 permutations (near-duplicate clustering only)
   │
   ├─ three-stage hierarchical classifier        src/trainer.py
   │     1. gate      clean source vs. obfuscated        → detector.onnx
   │     2. family    which obfuscator                   → family_classifier.onnx
   │     3. version   which version of that family       → version_classifier.onnx
   │
   └─ calibrated inference (CPU, ONNX Runtime)   src/classifier.py
         temperature scaling + isotonic regression, OOD rejection,
         per-version reliability gating, canonical naming
```

Each stage is an **ensemble of three estimators** — multinomial logistic
regression on the char block, logistic regression on the token block, and a
gradient-boosted tree (LightGBM) or extremely-randomised-trees model on the
structural block. The three probability matrices are merged into a single ONNX
graph per stage (weighted average, verified at export time to match the member
models to < 1e-6), so inference is one `session.run()` per stage.

## Install

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip install -r requirements.txt
```

Python 3.11+, CPU only, no CUDA, no GPU, works on Windows 10/11.

## Train

```bash
# Datasets are read from datasets/raw/<family>/<version>/ by default
python train.py

# Explicit roots (repeatable), parallel feature extraction, class cap
python train.py --dataset datasets/raw --dataset /path/to/more/samples \
                --max-per-class 250 --workers 4 --epochs 400

# Remote sources are imported into datasets/raw first
python train.py --git https://github.com/<owner>/<labelled-repo>.git
python train.py --hf <user>/<dataset-name>

python train.py --evaluate        # score the models you already have
python train.py --resume          # reuse the feature cache after an interruption
python train.py --retrain         # ignore the cache and refit from scratch
```

Training writes:

| Path | Contents |
| --- | --- |
| `models/detector.onnx` | obfuscation gate (clean vs. obfuscated) |
| `models/family_classifier.onnx` | family classifier |
| `models/version_classifier.onnx` | family/version classifier |
| `models/model_metadata.json` | label registry, calibration, weights, SHA-256 of every model |
| `models/feature_config.json` | exact feature schema the models were trained with |
| `reports/training_report.md`, `.json` | real dataset intake, per-class P/R/F1, confusion matrices, sizes |

Pipeline:

1. discover files (`--dataset`, git clone, HF dataset, CSV/JSON/JSONL/Parquet side-cars)
2. validate labels (in-file evidence vs. directory), SHA-256 dedupe, reject binaries
3. extract features in parallel, cached by content hash (`--cache`, invalidated by
   pipeline version + feature config)
4. cluster near-duplicates with MinHash/LSH
5. group-aware split (train/validation/test) — a near-duplicate cluster can never
   straddle a split, so reported accuracy is not leakage
6. fit the three ensembles, calibrate on validation, evaluate on the held-out test
   split, export and verify ONNX

## Detect

```bash
python detect.py script.lua                 # single file, human report
python detect.py script.lua --json          # canonical JSON
python detect.py script.lua --top 5 --verbose
python detect.py scripts/ --recursive       # folder mode
```

```json
{
  "file": "script.lua",
  "detected": true,
  "status": "version",
  "obfuscator": "Luraph",
  "version": "15.2",
  "display_name": "Luraph v15.2",
  "confidence": 0.987,
  "confidence_label": "Confidence: 98.7%",
  "obfuscation_probability": 0.999,
  "family_probabilities": {"Luraph": 0.987, "...": 0.0},
  "version_probabilities": {"Luraph v15.2": 0.94, "...": 0.0},
  "structural_analysis": {"VM structure": "Detected", "...": "..."}
}
```

`status` is one of `clean`, `family`, `version`, `unknown`. Folder mode returns
`{"files": [...]}`; per-file failures are reported on stderr and do not abort the
run. If `models/` has no trained models yet, the CLI exits with a clear message
telling you to run `train.py` first — it never fabricates a prediction.

## Dataset layout

```
datasets/raw/<family>/<version>/<anything>.lua
datasets/raw/none/source/<clean scripts>.lua        # negatives = plain Luau
```

Ragged repository layouts are handled too (`Luraph_15_2/`, `luraph-v15.2/`,
`terrorlua/luraph/v15,2/`), as are metadata side-cars:

```json
[{"path": "batch/sample.lua", "label": "luraph/v15.2"}]
```

`metadata.json`, `labels.json`, `metadata.jsonl`, `labels.csv` and Parquet files
are all read. Dataset roots are **not** committed (see `.gitignore`); see
[`datasets/SOURCES.md`](datasets/SOURCES.md) for the corpora used and their
provenance/licensing.

## Label rules

* Canonical family names live in `src/config/labels.json`; `LabelManager` maps
  aliases and messy directory names onto them and normalises version styles
  (`v15.2` for most families, `V3` for MoonSec).
* Presets and strength tiers (`Medium`, `ChaoticGood`, `2026Q3`, `ClosedBeta`, …)
  are recorded as a *preset*, not a version. The detector never reports them as a
  version.
* Conflicting version fragments (`luraph/v14/v15`) resolve to the family only.
* Unknown families resolve to `Unknown`; a sample whose in-file evidence
  contradicts its directory label is rejected at training time (`label-conflict`)
  instead of teaching the model a wrong class.

## Tests

```bash
.venv/bin/python -m pytest            # full suite
.venv/bin/python -m pytest -m "not slow"
```

The suite covers canonical naming (including `terrorlua/luraph/v15,2/`,
`Luraph_15_2/`, `luraph-v15.2/`), parser tolerance, content-blind features,
feature-cache invalidation, dataset discovery/metadata, group-aware splitting,
duplicate and label-conflict rejection, ONNX serving contract (input names,
probability matrix, checksums, binary LightGBM output repair), output hygiene
(no provenance leaks) and the detection CLI. Tests that need trained models skip
automatically when `models/model_metadata.json` is absent.

## Model artifacts in this revision

Trained models are produced by `train.py` and are not part of this commit: the
training corpus is not vendored here, and the ONNX bundle is only meaningful when
regenerated from the data it was fitted on. Run `python train.py` to create
`models/*.onnx`; `models/model_metadata.json` records the exact dataset statistics,
calibration and SHA-256 of everything that was produced, so a published model can
always be traced back to a reproducible run.

## Layout

```
train.py  detect.py  requirements.txt
src/
  config.py            configuration + pipeline/schema versions
  label_manager.py     canonical naming registry
  parser.py            Luau lexer + error-tolerant parser
  preprocessing.py     class streams, MinHash, binary detection
  feature_extractor.py char / token / structural / MinHash features
  dataset_loader.py    local, git, HF, CSV/JSON/JSONL/Parquet ingestion
  label_evidence.py    in-file obfuscator evidence (validation only)
  feature_cache.py     SQLite cache with invalidation
  trainer.py           assembly, splits, fitting, calibration, export, reports
  model_manager.py     model package loading and metadata
  onnx_ensemble.py     ONNX export, graph merging, validation
  evaluation.py        metrics, confusion matrices, report rendering
  classifier.py        hierarchical inference, rejection, canonical output
  output.py            path/provenance scrubbing for all human output
tests/
```
