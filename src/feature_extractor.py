"""Structural feature extraction for Luau obfuscator detection.

Three complementary feature blocks are produced for every sample:

``char``
    Hashed character n-grams over a *content-blind* token-class stream
    (identifiers -> ``I``, strings -> ``S0..S3``, numbers -> ``N0..NH``,
    keywords/operators kept verbatim).  This captures the shape of generated
    code without ever seeing literal text.

``token``
    Hashed token n-grams over the same class alphabet.  Captures generated
    idioms such as ``local I=OP( N0 )`` dispatch scaffolding.

``structural``
    ~150 named, human-interpretable statistics describing lexical habits,
    AST shape, control flow, virtual-machine scaffolding, string encoding and
    environment manipulation.

Everything here is deterministic and CPU-only; the same code path is used by
``train.py`` and ``detect.py`` so inference can never drift from training.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import FeatureConfig
from .parser import Node, Token, parse_tokens, tokenize
from .preprocessing import (
    StringStats,
    hash_ngrams,
    minhash_signature,
    number_class,
    read_source,
    token_class,
)

__all__ = [
    "FeatureVector",
    "FeatureExtractor",
    "STRUCTURAL_FEATURE_NAMES",
    "token_block_dim",
    "char_block_dim",
]

NODE_KINDS: Tuple[str, ...] = (
    "Chunk", "Block", "LocalAssign", "LocalFunction", "FunctionDecl", "FunctionExpr",
    "Assign", "If", "While", "Repeat", "NumericFor", "GenericFor", "Do", "Return",
    "Break", "Continue", "Goto", "Label", "TypeDecl", "Call", "MethodCall", "Field",
    "Index", "BinOp", "UnOp", "Table", "Number", "String", "Name", "Paren", "Vararg",
    "IfExpr", "TypeAssert", "ExprStat", "Unknown", "Truncated",
)

KEYWORDS: Tuple[str, ...] = (
    "and", "break", "do", "else", "elseif", "end", "false", "for", "function",
    "goto", "if", "in", "local", "nil", "not", "or", "repeat", "return", "then",
    "true", "until", "while", "continue",
)

OPERATORS: Tuple[str, ...] = (
    "+", "-", "*", "/", "//", "%", "^", "..", "==", "~=", "<", "<=", ">", ">=",
    "=", "#", "&", "|", "~", "<<", ">>", ";", ":", ",", ".", "::", "...",
)

# Library/environment surfaces that obfuscators touch in characteristic ways.
LIBRARY_SYMBOLS: Tuple[str, ...] = (
    "setmetatable", "getmetatable", "rawget", "rawset", "rawequal", "getfenv",
    "setfenv", "loadstring", "load", "require", "pcall", "xpcall", "select",
    "unpack", "table.concat", "table.insert", "table.remove", "table.sort",
    "string.char", "string.byte", "string.sub", "string.rep", "string.gsub",
    "string.format", "math.floor", "math.fmod", "math.ldexp", "bit32", "bit",
    "coroutine.wrap", "coroutine.create", "debug.info", "debug.getinfo",
    "debug.traceback", "tostring", "tonumber", "type", "next", "pairs", "ipairs",
    "_ENV", "game", "workspace", "Instance", "task",
)


def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator <= 0:
        return default
    return numerator / denominator


def _entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for value in counts.values():
        p = value / total
        entropy -= p * math.log2(p)
    return entropy


@dataclass
class SubtreeStats:
    nodes: int = 0
    ifs: int = 0
    loops: int = 0
    calls: int = 0
    tables: int = 0
    returns: int = 0
    numeric_index: int = 0
    arithmetic: int = 0
    comparisons: int = 0
    bitwise: int = 0
    string_literals: int = 0
    number_literals: int = 0
    functions: int = 0

    def add(self, other: "SubtreeStats") -> None:
        self.nodes += other.nodes
        self.ifs += other.ifs
        self.loops += other.loops
        self.calls += other.calls
        self.tables += other.tables
        self.returns += other.returns
        self.numeric_index += other.numeric_index
        self.arithmetic += other.arithmetic
        self.comparisons += other.comparisons
        self.bitwise += other.bitwise
        self.string_literals += other.string_literals
        self.number_literals += other.number_literals
        self.functions += other.functions


class _AstAnalyser:
    """Iterative AST traversal collecting structural statistics."""

    _LOOP_KINDS = {"While", "Repeat", "NumericFor", "GenericFor"}
    _ARITH = {"+", "-", "*", "/", "//", "%", "^"}
    _COMPARE = {"==", "~=", "<", "<=", ">", ">="}
    _BITWISE = {"&", "|", "~", "<<", ">>"}

    def __init__(self) -> None:
        self.kind_counts: Counter = Counter()
        self.depths: List[int] = []
        self.max_depth = 0
        self.function_nesting: List[int] = []
        self.params: List[int] = []
        self.vararg_functions = 0
        self.method_functions = 0
        self.locals_per_function: List[int] = []
        self.table_fields: List[int] = []
        self.table_hashed: List[int] = []
        self.table_numeric_only = 0
        self.table_string_only = 0
        self.call_args: List[int] = []
        self.dispatch_loops = 0
        self.loop_ifs: List[int] = []
        self.max_numeric_key = 0
        self.numeric_keys = 0
        self.big_tables = 0
        self.string_tables = 0
        self.if_inside_loop = 0
        self.chunk_statements = 0
        self.chunk_returns = 0
        self.top_level_functions = 0
        self.max_function_nodes = 0
        self.function_nodes: List[int] = []
        self.max_locals = 0
        self.assignment_count = 0
        self.return_count = 0
        self.break_count = 0
        self.goto_count = 0
        self.if_elseif = 0
        self.numeric_literal_in_table = 0
        self.string_literal_in_table = 0
        self.total_table_fields = 0
        self.subtree = SubtreeStats()

    # ------------------------------------------------------------------ helpers
    def analyse(self, root: Node) -> SubtreeStats:
        # Post-order iterative traversal: children are visited before parents so
        # subtree aggregates are available when a node is processed.
        stack: List[Tuple[Node, int, bool, int]] = [(root, 0, False, -1)]
        aggregates: Dict[int, SubtreeStats] = {}
        function_stack: List[int] = []
        while stack:
            node, depth, processed, function_id = stack.pop()
            if not processed:
                self.kind_counts[node.kind] += 1
                self.depths.append(depth)
                self.max_depth = max(self.max_depth, depth)
                current_function = function_id
                if node.kind == "FunctionExpr":
                    nesting = len(function_stack)
                    self.function_nesting.append(nesting)
                    params = int(node.extra.get("params", 0) or 0)
                    self.params.append(params)
                    if node.extra.get("vararg"):
                        self.vararg_functions += 1
                    if node.extra.get("is_method"):
                        self.method_functions += 1
                    function_stack.append(id(node))
                    current_function = id(node)
                if node.kind in ("LocalAssign",):
                    names = len(node.extra.get("names", []) or [])
                    self.max_locals = max(self.max_locals, names)
                    if function_stack:
                        self.locals_per_function.append(names)
                if node.kind in ("Assign",):
                    self.assignment_count += 1
                if node.kind == "Table":
                    fields = int(node.extra.get("fields", 0) or 0)
                    hashed = int(node.extra.get("hashed", 0) or 0)
                    array = int(node.extra.get("array", 0) or 0)
                    self.table_fields.append(fields)
                    self.table_hashed.append(hashed)
                    self.total_table_fields += fields
                    kinds = [child.kind for child in node.children]
                    if fields >= 32:
                        self.big_tables += 1
                    if fields >= 8 and kinds and all(k == "Number" for k in kinds):
                        self.table_numeric_only += 1
                    if fields >= 8 and kinds and all(k == "String" for k in kinds):
                        self.table_string_only += 1
                    if fields >= 32 and kinds and all(k == "String" for k in kinds):
                        self.string_tables += 1
                    for child in node.children:
                        if child.kind == "Number":
                            self.numeric_literal_in_table += 1
                        elif child.kind == "String":
                            self.string_literal_in_table += 1
                if node.kind in ("Call", "MethodCall"):
                    self.call_args.append(int(node.extra.get("args", 0) or 0))
                if node.kind == "Index" and len(node.children) >= 2:
                    key = node.children[1]
                    if key.kind == "Number":
                        self.numeric_keys += 1
                        try:
                            value = int(str(key.value).replace("_", ""), 0)
                        except (TypeError, ValueError):
                            value = 0
                        self.max_numeric_key = max(self.max_numeric_key, value)
                if node.kind == "BinOp":
                    operator = node.value
                    if operator in self._ARITH:
                        pass
                    if operator in self._BITWISE:
                        pass
                if node.kind == "If":
                    self.if_elseif += int(node.extra.get("elseif_count", 0) or 0)
                if node.kind == "Return":
                    self.return_count += 1
                if node.kind == "Break":
                    self.break_count += 1
                if node.kind == "Goto":
                    self.goto_count += 1
                stack.append((node, depth, True, current_function))
                for child in reversed(node.children):
                    stack.append((child, depth + 1, False, current_function))
                continue

            # Post-order: aggregate children then classify.
            stats = SubtreeStats(nodes=1)
            for child in node.children:
                child_stats = aggregates.get(id(child))
                if child_stats is not None:
                    stats.add(child_stats)
            if node.kind == "If":
                stats.ifs += 1
            elif node.kind in self._LOOP_KINDS:
                stats.loops += 1
            elif node.kind in ("Call", "MethodCall"):
                stats.calls += 1
            elif node.kind == "Table":
                stats.tables += 1
            elif node.kind == "Return":
                stats.returns += 1
            elif node.kind == "FunctionExpr":
                stats.functions += 1
                self.function_nodes.append(stats.nodes)
                self.max_function_nodes = max(self.max_function_nodes, stats.nodes)
            elif node.kind == "String":
                stats.string_literals += 1
            elif node.kind == "Number":
                stats.number_literals += 1
            elif node.kind == "BinOp":
                operator = node.value
                if operator in self._ARITH:
                    stats.arithmetic += 1
                elif operator in self._COMPARE:
                    stats.comparisons += 1
                elif operator in self._BITWISE:
                    stats.bitwise += 1
            elif node.kind == "Index" and len(node.children) >= 2 and node.children[1].kind == "Number":
                stats.numeric_index += 1
            aggregates[id(node)] = stats

            if node.kind in self._LOOP_KINDS:
                self.loop_ifs.append(stats.ifs)
                if stats.ifs >= 5 and stats.numeric_index >= 1 and stats.nodes >= 25:
                    self.dispatch_loops += 1
            if node.kind in ("If", "While", "Repeat", "NumericFor", "GenericFor"):
                for child in node.children:
                    if child.kind in self._LOOP_KINDS:
                        self.if_inside_loop += 0
            if node.kind == "Chunk":
                self.chunk_statements = len(node.children)
                self.chunk_returns = sum(1 for child in node.children if child.kind == "Return")
                self.top_level_functions = sum(
                    1 for child in node.children if child.kind in ("FunctionDecl", "LocalFunction")
                )
            if node.kind == "FunctionExpr":
                function_stack.pop() if function_stack and function_stack[-1] == id(node) else None
        root_stats = aggregates.get(id(root), SubtreeStats())
        self.subtree = root_stats
        return root_stats


@dataclass
class FeatureVector:
    char: np.ndarray
    token: np.ndarray
    structural: np.ndarray
    structural_names: Tuple[str, ...]
    summary: Dict[str, object] = field(default_factory=dict)
    ok: bool = True
    parse_errors: int = 0
    lex_errors: int = 0
    tokens: int = 0
    nodes: int = 0
    size: int = 0
    error: Optional[str] = None
    minhash: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint64))


class FeatureExtractor:
    """Single entry point for turning source text into model features."""

    def __init__(self, config: Optional[FeatureConfig] = None):
        self.config = config or FeatureConfig()

    # ------------------------------------------------------------------ public
    def extract_file(self, path: Path | str) -> FeatureVector:
        max_bytes = max(self.config.max_lex_bytes, self.config.max_parse_bytes)
        text = read_source(path, max_bytes=max_bytes)
        vector = self.extract_text(text)
        vector.size = len(text.encode("utf-8", errors="replace"))
        return vector

    def extract_text(self, text: str) -> FeatureVector:
        max_bytes = self.config.max_lex_bytes
        source = text[:max_bytes] if len(text) > max_bytes else text
        all_tokens, lex_errors = tokenize(source, keep_comments=True)
        comments = [token for token in all_tokens if token.kind == "comment"]
        tokens = [token for token in all_tokens if token.kind not in ("comment", "eof")]

        class_sequence = [token_class(token) for token in tokens][: self.config.max_sequence]
        stream = "|".join(class_sequence)
        char_block = hash_ngrams(
            list(stream),
            n_min=self.config.char_ngram_min,
            n_max=self.config.char_ngram_max,
            dim=self.config.char_ngram_dim,
            scale=self.config.count_scale,
        )
        token_block = hash_ngrams(
            class_sequence,
            n_min=self.config.token_ngram_min,
            n_max=self.config.token_ngram_max,
            dim=self.config.token_ngram_dim,
            scale=self.config.count_scale,
        )

        parse_slice, parse_truncated = self._parse_slice(tokens)
        parsed = parse_tokens(
            parse_slice,
            max_nodes=self.config.max_parse_nodes,
            max_errors=self.config.max_parse_errors,
            truncated_source=parse_truncated or len(text) > max_bytes,
        )
        structural, names, summary = self._structural_features(
            source=source,
            tokens=parse_slice,
            all_tokens=tokens,
            comments=comments,
            parsed=parsed,
            lex_errors=lex_errors,
        )
        return FeatureVector(
            char=char_block,
            token=token_block,
            structural=structural,
            structural_names=names,
            summary=summary,
            ok=parsed.ok,
            parse_errors=parsed.error_count,
            lex_errors=len(lex_errors),
            tokens=len(class_sequence),
            nodes=int(summary.get("nodes", 0) or 0),
            size=len(source.encode("utf-8", errors="replace")),
            minhash=minhash_signature(class_sequence, num_perm=64),
        )

    def _parse_slice(self, tokens: Sequence[Token]) -> Tuple[List[Token], bool]:
        """Take the largest token prefix within the AST byte budget."""
        budget = self.config.max_parse_bytes
        used = 0
        for index, token in enumerate(tokens):
            used += len(token.text) + 1
            if used > budget:
                return list(tokens[:index]), index < len(tokens)
        return list(tokens), False

    def minhash_for_text(self, text: str, *, num_perm: int = 64) -> np.ndarray:
        tokens, _ = tokenize(text[: self.config.max_lex_bytes])
        return minhash_signature([token_class(token) for token in tokens], num_perm=num_perm)

    # --------------------------------------------------------------- internals
    def _structural_features(
        self,
        *,
        source: str,
        tokens: Sequence[Token],
        all_tokens: Sequence[Token],
        comments: Sequence[Token],
        parsed,
        lex_errors: Sequence[str],
    ) -> Tuple[np.ndarray, Tuple[str, ...], Dict[str, object]]:
        values: List[float] = []
        names: List[str] = []

        def add(name: str, value: float) -> None:
            names.append(name)
            values.append(float(value) if math.isfinite(float(value)) else 0.0)

        class_sequence = [token_class(token) for token in all_tokens][: self.config.max_sequence]
        analyser = _AstAnalyser()
        root_stats = analyser.analyse(parsed.root)

        byte_length = max(1, len(source.encode("utf-8", errors="replace")))
        lines = source.count("\n") + 1
        token_total = max(1, len(class_sequence))

        # ---------------------------------------------------- size / density
        add("log_bytes", math.log1p(byte_length))
        add("lines_per_kb", _safe_div(lines, byte_length / 1024.0))
        add("tokens_per_byte", _safe_div(token_total, byte_length))
        add("tokens_per_line", _safe_div(token_total, lines))
        add("nodes_per_kb", _safe_div(root_stats.nodes, byte_length / 1024.0))
        add("nodes_per_token", _safe_div(root_stats.nodes, token_total))

        # ------------------------------------------- whitespace / formatting
        non_space = sum(1 for ch in source if not ch.isspace())
        add("whitespace_ratio", 1.0 - _safe_div(non_space, len(source) or 1))
        add("newline_ratio", _safe_div(source.count("\n"), len(source) or 1))
        add("semicolon_ratio", _safe_div(source.count(";"), token_total))
        line_lengths = [len(line) for line in source.split("\n")[:5000]]
        if line_lengths:
            add("avg_line_len", sum(line_lengths) / len(line_lengths))
            add("max_line_len", max(line_lengths))
            add("blank_line_ratio", sum(1 for length in line_lengths if length == 0) / len(line_lengths))
            sorted_lengths = sorted(line_lengths)
            add("median_line_len", sorted_lengths[len(sorted_lengths) // 2])
        else:
            add("avg_line_len", 0.0)
            add("max_line_len", 0.0)
            add("blank_line_ratio", 0.0)
            add("median_line_len", 0.0)
        add("tab_indent_ratio", _safe_div(source.count("\t"), lines))
        add("long_line_ratio", _safe_div(sum(1 for length in line_lengths if length > 200), lines))

        # ------------------------------------------------------ token classes
        class_counts = Counter(class_sequence)
        for cls in ("I", "N0", "N1", "N2", "N3", "NF", "NH", "NB", "S0", "S1", "S2", "S3"):
            add(f"ratio_{cls}", _safe_div(class_counts.get(cls, 0), token_total))
        for keyword in KEYWORDS:
            add(f"kw_{keyword}", _safe_div(class_counts.get(keyword, 0), token_total))
        for operator in OPERATORS:
            add(f"op_{operator}", _safe_div(class_counts.get(operator, 0), token_total))
        add("token_class_entropy", _entropy(class_counts))
        add("distinct_token_classes", len(class_counts))

        # ------------------------------------------------------- identifiers
        name_lengths = [len(token.text) for token in tokens if token.kind == "name"]
        distinct_names = len({token.text for token in tokens if token.kind == "name"})
        if name_lengths:
            add("ident_mean_len", sum(name_lengths) / len(name_lengths))
            add("ident_max_len", max(name_lengths))
            add("ident_single_char_ratio", sum(1 for n in name_lengths if n == 1) / len(name_lengths))
            add("ident_long_ratio", sum(1 for n in name_lengths if n > 8) / len(name_lengths))
            add("ident_distinct_ratio", _safe_div(distinct_names, len(name_lengths)))
        else:
            add("ident_mean_len", 0.0)
            add("ident_max_len", 0.0)
            add("ident_single_char_ratio", 0.0)
            add("ident_long_ratio", 0.0)
            add("ident_distinct_ratio", 0.0)

        # --------------------------------------------------- literals / strings
        string_stats = StringStats()
        numeric_values: List[str] = []
        numeric_classes: Counter = Counter()
        for token in tokens:
            if token.kind == "string":
                string_stats.add(token.text)
            elif token.kind == "number":
                numeric_values.append(token.text)
                numeric_classes[number_class(token.text)] += 1
        add("string_count_ratio", _safe_div(string_stats.count, token_total))
        add("string_mean_len", _safe_div(string_stats.total_length, string_stats.count))
        add("string_max_len", string_stats.max_length)
        add("string_decimal_escape_ratio", _safe_div(string_stats.decimal_escapes, string_stats.count))
        add("string_hex_escape_ratio", _safe_div(string_stats.hex_escapes, string_stats.count))
        add("string_long_bracket_ratio", _safe_div(string_stats.long_brackets, string_stats.count))
        add("string_base64ish_ratio", _safe_div(string_stats.base64_like, string_stats.count))
        add("string_high_entropy_ratio", _safe_div(string_stats.high_entropy, string_stats.count))
        add("number_count_ratio", _safe_div(len(numeric_values), token_total))
        add("number_distinct_ratio", _safe_div(len(set(numeric_values)), len(numeric_values) or 1))
        add("number_hex_ratio", _safe_div(numeric_classes.get("NH", 0), len(numeric_values) or 1))
        add("number_float_ratio", _safe_div(numeric_classes.get("NF", 0), len(numeric_values) or 1))
        add("number_large_ratio", _safe_div(
            numeric_classes.get("N2", 0) + numeric_classes.get("N3", 0), len(numeric_values) or 1
        ))
        add("number_small_ratio", _safe_div(numeric_classes.get("N0", 0), len(numeric_values) or 1))

        # ------------------------------------------------- comments presence
        comment_chars = sum(len(token.text) for token in comments)
        add("comment_ratio", _safe_div(comment_chars, len(source) or 1))
        add("comment_count_per_kb", _safe_div(len(comments), byte_length / 1024.0))

        # ------------------------------------------------------ AST node mix
        for kind in NODE_KINDS:
            add(f"node_{kind}", _safe_div(analyser.kind_counts.get(kind, 0), max(1, root_stats.nodes)))
        if analyser.depths:
            sorted_depths = sorted(analyser.depths)
            add("ast_max_depth", analyser.max_depth)
            add("ast_mean_depth", sum(analyser.depths) / len(analyser.depths))
            add("ast_p95_depth", sorted_depths[int(0.95 * (len(sorted_depths) - 1))])
        else:
            add("ast_max_depth", 0.0)
            add("ast_mean_depth", 0.0)
            add("ast_p95_depth", 0.0)

        function_count = max(1, analyser.kind_counts.get("FunctionExpr", 0))
        add("function_count", analyser.kind_counts.get("FunctionExpr", 0))
        add("function_nesting_max", max(analyser.function_nesting) if analyser.function_nesting else 0)
        add("function_nesting_mean", _safe_div(sum(analyser.function_nesting), len(analyser.function_nesting) or 1))
        add("function_params_mean", _safe_div(sum(analyser.params), len(analyser.params) or 1))
        add("function_params_max", max(analyser.params) if analyser.params else 0)
        add("function_params_over10_ratio", _safe_div(sum(1 for p in analyser.params if p >= 10), len(analyser.params) or 1))
        add("function_vararg_ratio", _safe_div(analyser.vararg_functions, function_count))
        add("function_method_ratio", _safe_div(analyser.method_functions, function_count))
        add("function_nodes_max", analyser.max_function_nodes)
        add("function_nodes_mean", _safe_div(sum(analyser.function_nodes), len(analyser.function_nodes) or 1))
        add("locals_per_function", _safe_div(sum(analyser.locals_per_function), len(analyser.locals_per_function) or 1))
        add("locals_max", analyser.max_locals)

        add("loops_per_function", _safe_div(root_stats.loops, function_count))
        add("ifs_per_function", _safe_div(root_stats.ifs, function_count))
        add("calls_per_function", _safe_div(root_stats.calls, function_count))
        add("tables_per_function", _safe_div(root_stats.tables, function_count))
        add("returns_per_function", _safe_div(root_stats.returns, function_count))
        add("elseif_ratio", _safe_div(analyser.if_elseif, max(1, root_stats.ifs)))
        add("call_args_mean", _safe_div(sum(analyser.call_args), len(analyser.call_args) or 1))
        add("call_args_max", max(analyser.call_args) if analyser.call_args else 0)
        add("table_fields_mean", _safe_div(sum(analyser.table_fields), len(analyser.table_fields) or 1))
        add("table_fields_max", max(analyser.table_fields) if analyser.table_fields else 0)
        add("table_hashed_ratio", _safe_div(sum(analyser.table_hashed), analyser.total_table_fields or 1))
        add("table_big_count", analyser.big_tables)
        add("table_numeric_only_count", analyser.table_numeric_only)
        add("table_string_only_count", analyser.table_string_only)
        add("table_string_big_count", analyser.string_tables)
        add("table_numeric_literal_ratio", _safe_div(analyser.numeric_literal_in_table, analyser.total_table_fields or 1))
        add("table_string_literal_ratio", _safe_div(analyser.string_literal_in_table, analyser.total_table_fields or 1))

        add("binop_arithmetic_ratio", _safe_div(root_stats.arithmetic, max(1, analyser.kind_counts.get("BinOp", 0))))
        add("binop_comparison_ratio", _safe_div(root_stats.comparisons, max(1, analyser.kind_counts.get("BinOp", 0))))
        add("binop_bitwise_ratio", _safe_div(root_stats.bitwise, max(1, analyser.kind_counts.get("BinOp", 0))))
        add("binop_per_node", _safe_div(analyser.kind_counts.get("BinOp", 0), max(1, root_stats.nodes)))
        add("comparisons_per_if", _safe_div(root_stats.comparisons, max(1, root_stats.ifs)))

        # -------------------------------------------- virtual machine signals
        add("vm_dispatch_loops", analyser.dispatch_loops)
        add("vm_dispatch_loop_ratio", _safe_div(analyser.dispatch_loops, max(1, root_stats.loops)))
        add("vm_max_ifs_in_loop", max(analyser.loop_ifs) if analyser.loop_ifs else 0)
        add("vm_mean_ifs_in_loop", _safe_div(sum(analyser.loop_ifs), len(analyser.loop_ifs) or 1))
        add("vm_numeric_index_ratio", _safe_div(root_stats.numeric_index, max(1, analyser.kind_counts.get("Index", 0))))
        add("vm_numeric_keys", analyser.numeric_keys)
        add("vm_max_numeric_key", math.log1p(analyser.max_numeric_key))
        add("vm_index_per_node", _safe_div(analyser.kind_counts.get("Index", 0), max(1, root_stats.nodes)))
        add("vm_chunk_statements", analyser.chunk_statements)
        add("vm_chunk_returns", analyser.chunk_returns)
        add("vm_top_level_functions", analyser.top_level_functions)
        add("vm_assignments", analyser.assignment_count)
        add("vm_breaks", analyser.break_count)
        add("vm_gotos", analyser.goto_count)
        add("vm_returns", analyser.return_count)
        add("vm_deep_loops", _safe_div(analyser.kind_counts.get("While", 0) + analyser.kind_counts.get("Repeat", 0), max(1, root_stats.loops)))

        lowered = source.lower()
        add("parse_ok", 1.0 if parsed.ok else 0.0)
        add("parse_error_ratio", _safe_div(parsed.error_count, max(1, parsed.token_count)))
        add("parse_truncated", 1.0 if parsed.truncated else 0.0)
        add("lex_error_ratio", _safe_div(len(lex_errors), max(1, token_total)))
        add("parse_coverage", _safe_div(root_stats.nodes, max(1, token_total)))

        # Library / environment surface usage (identifier-level, content blind).
        for symbol in LIBRARY_SYMBOLS:
            needle = symbol.lower()
            if "." in needle:
                head, _, tail = needle.partition(".")
                count = lowered.count(f"{head}.{tail}")
            else:
                count = lowered.count(needle)
            add(f"lib_{needle.replace('.', '_')}", _safe_div(count, max(1, token_total) / 100.0))

        # Aggregate obfuscation-signalling scores (also used for the CLI's
        # human-readable structural analysis, never for classification).
        encoded = min(1.0, _safe_div(string_stats.decimal_escapes + string_stats.hex_escapes, string_stats.count or 1))
        add("score_string_encoding", encoded)
        add("score_vm_structure", min(1.0, (
            (1.0 if analyser.dispatch_loops > 0 else 0.0) * 0.5
            + min(1.0, analyser.dispatch_loops / 3.0) * 0.2
            + (1.0 if (max(analyser.params) if analyser.params else 0) >= 12 else 0.0) * 0.2
            + min(1.0, root_stats.numeric_index / 50.0) * 0.1
        )))
        add("score_control_flow", min(1.0, _safe_div(root_stats.ifs, function_count) / 12.0))
        add("score_opcode_dispatch", min(1.0, (
            min(1.0, analyser.dispatch_loops / 2.0) * 0.6
            + min(1.0, analyser.big_tables / 2.0) * 0.4
        )))

        summary = {
            "parse_ok": parsed.ok,
            "parse_errors": parsed.error_count,
            "tokens": len(class_sequence),
            "nodes": root_stats.nodes,
            "functions": analyser.kind_counts.get("FunctionExpr", 0),
            "max_depth": analyser.max_depth,
            "dispatch_loops": analyser.dispatch_loops,
            "encoded_string_ratio": round(encoded, 4),
            "string_count": string_stats.count,
            "big_tables": analyser.big_tables,
            "numeric_index_ratio": round(_safe_div(root_stats.numeric_index, max(1, analyser.kind_counts.get("Index", 0))), 4),
            "scores": {
                "vm_structure": round(values[names.index("score_vm_structure")], 4),
                "control_flow": round(values[names.index("score_control_flow")], 4),
                "string_encoding": round(encoded, 4),
                "opcode_dispatch": round(values[names.index("score_opcode_dispatch")], 4),
            },
            "truncated": parsed.truncated or len(source) > self.config.max_parse_bytes,
        }
        return np.asarray(values, dtype=np.float32), tuple(names), summary


def char_block_dim(config: Optional[FeatureConfig] = None) -> int:
    return (config or FeatureConfig()).char_ngram_dim


def token_block_dim(config: Optional[FeatureConfig] = None) -> int:
    return (config or FeatureConfig()).token_ngram_dim


STRUCTURAL_FEATURE_NAMES: Tuple[str, ...] = FeatureExtractor().extract_text("local x = 1\nreturn x\n").structural_names
