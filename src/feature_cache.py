"""Persistent feature cache (SQLite, incremental).

Features are expensive to compute (parsing megabytes of generated Lua), so they
are cached keyed on ``(sha256, pipeline_version, extractor_signature)``.  Adding
new samples only computes features for the new files, and any change to
:data:`src.config.PIPELINE_VERSION` - or to the extractor configuration - makes
old rows unreachable instead of silently mixing incompatible vectors.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import FEATURE_SCHEMA_VERSION, PIPELINE_VERSION, FeatureConfig
from .feature_extractor import FeatureVector

__all__ = ["FeatureCache", "extractor_signature"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS features (
    sha TEXT NOT NULL,
    pipeline TEXT NOT NULL,
    extractor TEXT NOT NULL,
    char BLOB NOT NULL,
    token BLOB NOT NULL,
    structural BLOB NOT NULL,
    minhash BLOB,
    summary TEXT NOT NULL,
    tokens INTEGER NOT NULL,
    size INTEGER NOT NULL,
    parse_errors INTEGER NOT NULL,
    lex_errors INTEGER NOT NULL,
    schema INTEGER NOT NULL,
    PRIMARY KEY (sha, pipeline, extractor)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def extractor_signature(config: FeatureConfig) -> str:
    """Stable digest of everything that can change a feature vector."""
    payload = {
        "pipeline": PIPELINE_VERSION,
        "schema": FEATURE_SCHEMA_VERSION,
        "char": [config.char_ngram_min, config.char_ngram_max, config.char_ngram_dim],
        "token": [config.token_ngram_min, config.token_ngram_max, config.token_ngram_dim],
        "caps": [config.max_lex_bytes, config.max_parse_bytes, config.max_parse_nodes, config.max_sequence],
        "scale": config.count_scale,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class CachedFeatures:
    char: np.ndarray
    token: np.ndarray
    structural: np.ndarray
    minhash: np.ndarray
    summary: Dict[str, object]
    tokens: int
    size: int
    parse_errors: int
    lex_errors: int

    @classmethod
    def from_vector(cls, vector: FeatureVector, minhash: np.ndarray) -> "CachedFeatures":
        return cls(
            char=vector.char,
            token=vector.token,
            structural=vector.structural,
            minhash=minhash,
            summary=vector.summary,
            tokens=vector.tokens,
            size=vector.size,
            parse_errors=vector.parse_errors,
            lex_errors=vector.lex_errors,
        )


def _pack(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)
    return buffer.getvalue()


def _unpack(blob: bytes) -> np.ndarray:
    return np.load(io.BytesIO(blob), allow_pickle=False)


class FeatureCache:
    """Thread-safe SQLite-backed cache of extracted feature vectors."""

    def __init__(self, path: Path | str, config: FeatureConfig):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.signature = extractor_signature(config)
        self._local = threading.local()
        self._lock = threading.Lock()
        connection = self._connection()
        connection.executescript(_SCHEMA)
        connection.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('pipeline', ?)",
            (f"{PIPELINE_VERSION}|{self.signature}",),
        )
        connection.commit()

    def _connection(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(str(self.path), timeout=60.0, check_same_thread=False)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            self._local.connection = connection
        return connection

    # ------------------------------------------------------------------- access
    def get(self, sha: str) -> Optional[CachedFeatures]:
        row = self._connection().execute(
            "SELECT char, token, structural, minhash, summary, tokens, size, parse_errors, lex_errors "
            "FROM features WHERE sha=? AND pipeline=? AND extractor=?",
            (sha, PIPELINE_VERSION, self.signature),
        ).fetchone()
        if row is None:
            return None
        return CachedFeatures(
            char=_unpack(row[0]),
            token=_unpack(row[1]),
            structural=_unpack(row[2]),
            minhash=_unpack(row[3]) if row[3] else np.zeros(0, dtype=np.uint64),
            summary=json.loads(row[4]),
            tokens=row[5],
            size=row[6],
            parse_errors=row[7],
            lex_errors=row[8],
        )

    def get_many(self, shas: Sequence[str]) -> Dict[str, CachedFeatures]:
        found: Dict[str, CachedFeatures] = {}
        for sha in shas:
            item = self.get(sha)
            if item is not None:
                found[sha] = item
        return found

    def put(self, sha: str, features: CachedFeatures) -> None:
        with self._lock:
            connection = self._connection()
            connection.execute(
                "INSERT OR REPLACE INTO features"
                "(sha, pipeline, extractor, char, token, structural, minhash, summary, tokens, size,"
                " parse_errors, lex_errors, schema) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    sha,
                    PIPELINE_VERSION,
                    self.signature,
                    _pack(features.char),
                    _pack(features.token),
                    _pack(features.structural),
                    _pack(features.minhash) if features.minhash is not None and features.minhash.size else None,
                    json.dumps(features.summary),
                    features.tokens,
                    features.size,
                    features.parse_errors,
                    features.lex_errors,
                    FEATURE_SCHEMA_VERSION,
                ),
            )
            connection.commit()

    def contains(self, sha: str) -> bool:
        row = self._connection().execute(
            "SELECT 1 FROM features WHERE sha=? AND pipeline=? AND extractor=?",
            (sha, PIPELINE_VERSION, self.signature),
        ).fetchone()
        return row is not None

    def stats(self) -> Dict[str, object]:
        connection = self._connection()
        total = connection.execute("SELECT COUNT(*) FROM features").fetchone()[0]
        current = connection.execute(
            "SELECT COUNT(*) FROM features WHERE pipeline=? AND extractor=?",
            (PIPELINE_VERSION, self.signature),
        ).fetchone()[0]
        return {
            "rows_total": total,
            "rows_current_pipeline": current,
            "pipeline_version": PIPELINE_VERSION,
            "extractor_signature": self.signature,
            "path": str(self.path),
        }

    def purge_stale(self) -> int:
        """Delete rows produced by earlier pipelines/extractor configurations."""
        with self._lock:
            connection = self._connection()
            cursor = connection.execute(
                "DELETE FROM features WHERE pipeline<>? OR extractor<>?",
                (PIPELINE_VERSION, self.signature),
            )
            connection.commit()
            return cursor.rowcount

    def close(self) -> None:
        connection = getattr(self._local, "connection", None)
        if connection is not None:
            connection.close()
            self._local.connection = None
