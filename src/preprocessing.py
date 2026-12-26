"""Preprocessing primitives shared by training and inference.

Design notes
------------
Feature extraction is **content blind**: identifiers collapse to a single class,
string literals collapse to a length class and numeric literals collapse to a
shape class.  This has three consequences:

* obfuscator watermarks embedded in comments, strings or identifiers cannot leak
  into the model (a "MoonSec" banner becomes ``S``/``I`` like any other text);
* the features stay meaningful after identifier renaming and string encryption;
* the model is forced to learn *structure* rather than memorised literals.

The same functions are used by ``train.py`` and ``detect.py``; the pipeline
version in :mod:`src.config` guarantees a cache built by an older pipeline is
never reused.
"""

from __future__ import annotations

import hashlib
import math
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .parser import Token, tokenize

__all__ = [
    "read_source",
    "sha256_bytes",
    "sha256_text",
    "normalise_newlines",
    "token_classes",
    "class_stream",
    "hash_ngrams",
    "token_class_sequence",
    "minhash_signature",
    "jaccard",
    "is_binary",
    "SourceReadError",
]

_BOM = "\ufeff"
_DECODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


class SourceReadError(RuntimeError):
    """Raised when a sample cannot be read as text."""


def normalise_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8", errors="replace"))


def is_binary(data: bytes, sample: int = 4096) -> bool:
    chunk = data[:sample]
    if not chunk:
        return False
    if b"\x00" in chunk:
        return True
    printable = sum(1 for byte in chunk if byte in b"\n\r\t" or 32 <= byte < 127)
    return printable / len(chunk) < 0.60


def read_source(path: Path | str, max_bytes: Optional[int] = None) -> str:
    """Read a Lua/Luau sample defensively.

    Returns text with normalised newlines and any BOM removed.  Raises
    :class:`SourceReadError` for unreadable/binary files so callers can skip the
    sample rather than crash.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:  # permission, deleted file, directory, ...
        raise SourceReadError(f"cannot read {path.name}: {exc}") from exc
    if max_bytes is not None:
        raw = raw[:max_bytes]
    if is_binary(raw):
        raise SourceReadError(f"{path.name}: binary payload")
    for encoding in _DECODINGS:
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - latin-1 always succeeds
        text = raw.decode("utf-8", errors="replace")
    if text.startswith(_BOM):
        text = text[1:]
    return normalise_newlines(text)


# --------------------------------------------------------------------------- #
# Content-blind token classes
# --------------------------------------------------------------------------- #
_OP_CLASS = {
    "+": "OP+", "-": "OP-", "*": "OP*", "/": "OP/", "//": "OP//", "%": "OP%",
    "^": "OP^", "..": "OP..", "==": "OP==", "~=": "OP~=", "<": "OP<", "<=": "OP<=",
    ">": "OP>", ">=": "OP>=", "=": "OP=", ";": "OP;", ":": "OP:", ",": "OP,",
    ".": "OP.", "(": "OP(", ")": "OP)", "{": "OP{", "}": "OP}", "[": "OP[",
    "]": "OP]", "#": "OP#", "&": "OP&", "|": "OP|", "~": "OP~", "<<": "OP<<",
    ">>": "OP>>", "::": "OP::", "->": "OP->", "...": "OP...", "+=": "OP+=",
    "-=": "OP-=", "*=": "OP*=", "/=": "OP/=", "//=": "OP//=", "%=": "OP%=",
    "^=": "OP^=", "..=": "OP..=", "&=": "OP&=", "|=": "OP|=",
}

_ESCAPE_DECIMAL = re.compile(r"\\\d{1,3}")
_ESCAPE_HEX = re.compile(r"\\x[0-9a-fA-F]{2}")
_BASE64ISH = re.compile(r"^[A-Za-z0-9+/=_-]+$")


def number_class(text: str) -> str:
    lowered = text.lower()
    if lowered.startswith("0x") or "p" in lowered and lowered.startswith("0x"):
        return "NH"
    if lowered.startswith("0b"):
        return "NB"
    if "." in lowered or "e" in lowered:
        return "NF"
    digits = lowered.replace("_", "")
    try:
        value = int(digits)
    except ValueError:
        return "NF"
    if value <= 255:
        return "N0"
    if value <= 65535:
        return "N1"
    if value <= 2**31:
        return "N2"
    return "N3"


def string_class(text: str) -> str:
    length = len(text)
    if length <= 8:
        return "S0"
    if length <= 32:
        return "S1"
    if length <= 128:
        return "S2"
    return "S3"


def token_class(token: Token) -> str:
    kind = token.kind
    if kind == "name":
        return "I"
    if kind == "number":
        return number_class(token.text)
    if kind == "string":
        return string_class(token.text)
    if kind == "keyword":
        return token.text
    if kind == "op":
        return _OP_CLASS.get(token.text, "OP?")
    return "?"


def token_class_sequence(tokens: Iterable[Token]) -> List[str]:
    return [token_class(token) for token in tokens if token.kind != "eof"]


def class_stream(tokens: Iterable[Token]) -> str:
    """Whitespace-free stream of token classes (the char n-gram alphabet)."""
    return "|".join(token_class_sequence(tokens))


# --------------------------------------------------------------------------- #
# Hashing helpers
# --------------------------------------------------------------------------- #
def _scale(counts: np.ndarray, mode: str) -> np.ndarray:
    if mode == "log1p":
        return np.log1p(counts, dtype=np.float32)
    if mode == "binary":
        return (counts > 0).astype(np.float32)
    return counts.astype(np.float32, copy=False)


def hash_ngrams(
    sequence: Sequence[str],
    *,
    n_min: int,
    n_max: int,
    dim: int,
    scale: str = "log1p",
) -> np.ndarray:
    """Hashed n-gram counts over a sequence of discrete classes.

    ``crc32`` is used because it is deterministic across platforms, C-speed and
    good enough for a 2k-wide feature space.
    """
    vector = np.zeros(dim, dtype=np.float32)
    length = len(sequence)
    if length == 0:
        return vector
    joined = "\x1f".join(sequence)
    for n in range(n_min, n_max + 1):
        if n > length:
            break
        for start in range(length - n + 1):
            if n == 1:
                key = sequence[start]
            else:
                key = "\x1f".join(sequence[start : start + n])
            index = zlib.crc32(key.encode("utf-8", errors="replace")) % dim
            vector[index] += 1.0
    if n_min == 1 and n_max == 1:  # pragma: no cover - not used
        _ = joined
    return _scale(vector, scale)


def minhash_signature(
    sequence: Sequence[str], *, num_perm: int = 64, shingle: int = 5
) -> np.ndarray:
    """MinHash signature over token-class shingles (near-duplicate clustering)."""
    signature = np.full(num_perm, 2**32 - 1, dtype=np.uint64)
    length = len(sequence)
    if length == 0:
        return signature
    shingles: List[str] = []
    if length < shingle:
        shingles.append("\x1f".join(sequence))
    else:
        for start in range(0, length - shingle + 1, max(1, shingle // 2)):
            shingles.append("\x1f".join(sequence[start : start + shingle]))
    salts = _SALTS[num_perm] if num_perm in _SALTS else _make_salts(num_perm)
    for shingle_text in shingles:
        base = shingle_text.encode("utf-8", errors="replace")
        crc = zlib.crc32(base)
        for perm in range(num_perm):
            hashed = (crc ^ salts[perm]) * 2654435761 & 0xFFFFFFFF
            if hashed < signature[perm]:
                signature[perm] = hashed
    return signature


_SALT_CACHE: dict = {}


def _make_salts(num_perm: int) -> np.ndarray:
    rng = np.random.default_rng(0xC0FFEE)
    salts = rng.integers(0, 2**32, size=num_perm, dtype=np.uint64)
    return salts


class _Salts(dict):
    def __missing__(self, key: int) -> np.ndarray:  # pragma: no cover - cache
        value = _make_salts(int(key))
        self[key] = value
        return value


_SALTS = _Salts()


def jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    if sig_a.shape != sig_b.shape or sig_a.size == 0:
        return 0.0
    return float(np.mean(sig_a == sig_b))


# --------------------------------------------------------------------------- #
# String literal statistics used by structural features
# --------------------------------------------------------------------------- #
@dataclass
class StringStats:
    count: int = 0
    total_length: int = 0
    max_length: int = 0
    decimal_escapes: int = 0
    hex_escapes: int = 0
    long_brackets: int = 0
    base64_like: int = 0
    high_entropy: int = 0

    def add(self, literal: str) -> None:
        self.count += 1
        self.total_length += len(literal)
        self.max_length = max(self.max_length, len(literal))
        if _ESCAPE_DECIMAL.search(literal):
            self.decimal_escapes += 1
        if _ESCAPE_HEX.search(literal):
            self.hex_escapes += 1
        if literal.startswith("[[") or literal.startswith("[="):
            self.long_brackets += 1
        body = literal.strip("'\"`[]=")
        if len(body) >= 8 and _BASE64ISH.match(body):
            self.base64_like += 1
        if len(body) >= 8 and _entropy(body) > 3.5:
            self.high_entropy += 1


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = {}
    for char in text:
        counts[char] = counts.get(char, 0) + 1
    total = len(text)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def tokenize_with_stats(text: str, *, max_bytes: int):
    """Tokenise once for both the n-gram blocks and structural statistics."""
    source = text[:max_bytes] if len(text) > max_bytes else text
    tokens, errors = tokenize(source)
    return tokens, errors, source
