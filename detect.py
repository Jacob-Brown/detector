#!/usr/bin/env python
"""Detect the obfuscator (and version) used to protect a Roblox Luau script.

Examples
--------
    python detect.py input.lua
    python detect.py input.lua --json
    python detect.py input.lua --top 5 --verbose
    python detect.py scripts/ --recursive
    python detect.py folder/

The detector loads the trained ONNX models from ``models/`` and runs inference on
the CPU.  It never trains and never downloads anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.classifier import DetectionError, ObfuscatorDetector, Prediction  # noqa: E402
from src.config import PROJECT_ROOT  # noqa: E402
from src.model_manager import ModelNotTrainedError  # noqa: E402

SUPPORTED_SUFFIXES = {".lua", ".luau", ".txt"}


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="detect.py",
        description="Identify the obfuscator and version of Roblox Luau scripts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("path", type=Path, nargs="+", help="file or directory to analyse")
    parser.add_argument("--json", action="store_true", help="emit canonical JSON instead of a report")
    parser.add_argument("--top", type=int, default=5, help="how many family probabilities to display (default 5)")
    parser.add_argument("--verbose", action="store_true", help="show diagnostics and the feature summary")
    parser.add_argument("--recursive", action="store_true", help="recurse into sub-directories of a folder")
    parser.add_argument("--model-dir", type=Path, default=None, help="directory containing the trained models")
    return parser


def collect_files(paths, *, recursive: bool) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            pattern = "**/*" if recursive else "*"
            files.extend(
                sorted(
                    candidate
                    for candidate in path.glob(pattern)
                    if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES
                )
            )
        elif path.is_file():
            files.append(path)
        else:
            print(f"warning: {path} does not exist", file=sys.stderr)
    return files


def main(argv=None) -> int:
    _configure_console()
    args = build_parser().parse_args(argv)
    if args.top < 1:
        print("error: --top must be at least 1", file=sys.stderr)
        return 2

    files = collect_files(args.path, recursive=args.recursive)
    if not files:
        print(
            "error: no .lua/.luau files to analyse.\n"
            "Pass a file (python detect.py input.lua) or a directory (python detect.py folder/).",
            file=sys.stderr,
        )
        return 2

    try:
        detector = ObfuscatorDetector(args.model_dir or PROJECT_ROOT / "models")
    except ModelNotTrainedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    predictions: list[Prediction] = []
    failures = 0
    for path in files:
        try:
            predictions.append(detector.detect_file(path))
        except DetectionError as exc:
            failures += 1
            print(f"warning: {exc}", file=sys.stderr)
        except Exception as exc:  # never crash the whole batch on one bad file
            failures += 1
            print(f"warning: failed to analyse {path.name}: {exc}", file=sys.stderr)

    if args.json:
        payload = [prediction.to_json() for prediction in predictions]
        if len(payload) == 1:
            print(json.dumps(payload[0], indent=2))
        else:
            print(json.dumps({"files": payload}, indent=2))
        return 0 if predictions else 1

    for index, prediction in enumerate(predictions):
        if index:
            print()
        print(detector.render(prediction, top=args.top, verbose=args.verbose))
    if failures:
        print(f"\n{failures} file(s) could not be analysed.", file=sys.stderr)
    return 0 if predictions else 1


if __name__ == "__main__":
    raise SystemExit(main())
