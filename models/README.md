# Trained models

This directory is populated by `train.py`:

| File | Stage |
| --- | --- |
| `detector.onnx` | obfuscation gate — clean source vs. obfuscated |
| `family_classifier.onnx` | family classifier (which obfuscator) |
| `version_classifier.onnx` | family/version classifier |
| `model_metadata.json` | canonical label registry, calibration, ensemble weights, SHA-256 + size of every model |
| `feature_config.json` | exact feature schema the models were trained with |
| `blocks/` | the per-block sub-models that were merged into each stage graph |

All three `.onnx` files are required at inference time; `detect.py` exits with a
clear message if they are missing (it never invents a prediction).

Trained artifacts are **not** committed: they are only meaningful together with
the corpus they were fitted on, and `model_metadata.json` records the dataset
statistics, calibration and checksums needed to trace a published bundle back to
its run. Regenerate with:

```bash
python train.py --dataset datasets/raw --workers 4
```
