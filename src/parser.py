"""A tolerant Luau/Lua lexer and parser used for structural feature extraction.

The parser is deliberately forgiving: obfuscated scripts are frequently close to
the limits of the grammar (truncated files, exotic escapes, generated
expressions thousands of nodes deep).  Anything the parser cannot understand
becomes an ``Unknown`` node and an entry in ``ParseResult.errors``; the caller
still receives a usable partial AST.  Nothing in the detector depends on the
parse succeeding - lexical/byte-level features always remain available.

The parser never *evaluates* anything; it only records structure.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

__all__ = [
    "Token",
    "Lexer",
    "LexError",
    "Node",
    "ParseResult",
    "Parser",
    "ParseError",
    "LEXER_VERSION",
    "tokenize",
    "parse",
    "walk",
]

#: Bumped whenever tokenisation changes (feature cache key component).
LEXER_VERSION = "lex-3"

KEYWORDS = frozenset(
    {
        "and", "break", "do", "else", "elseif", "end", "false", "for", "function",
        "goto", "if", "in", "local", "nil", "not", "or", "repeat", "return",
        "then", "true", "until", "while",
        # Luau additions
        "continue",
    }
)

_LONG_BRACKET_OPEN = re.compile(r"\[(=*)\[")
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUMBER_RE = re.compile(
    r"""
    (?:
        0[xX][0-9a-fA-F_]*(?:\.[0-9a-fA-F_]*)?(?:[pP][+-]?\d+)?
      | 0[bB][01_]+
      | (?:\d[\d_]*)?\.\d[\d_]*(?:[eE][+-]?\d+)?
      | \d[\d_]*(?:\.(?!\.)[\d_]*)?(?:[eE][+-]?\d+)?
    )
    """,
    re.VERBOSE,
)
_MULTI_OPS = (
    "...", "..=", "==", "~=", "<=", ">=", "<<", ">>", "//", "+=", "-=", "*=",
    "/=", "%=", "^=", "&=", "|=", "..", "::", "->",
)
_SINGLE_OPS = frozenset("+-*/%^#&~|<>=(){}[];:,.")


class LexError(Exception):
    pass


@dataclass(slots=True)
class Token:
    kind: str  # name | number | string | keyword | op | eof
    text: str
    line: int

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"Token({self.kind},{self.text!r},L{self.line})"


class Lexer:
    """Hand-written lexer for Lua 5.1-5.4 and Luau source text."""

    def __init__(self, text: str, *, keep_comments: bool = False):
        self.text = text
        self.pos = 0
        self.line = 1
        self.keep_comments = keep_comments
        self.errors: List[str] = []
        self.length = len(text)

    # ------------------------------------------------------------------ helpers
    def _advance(self, count: int) -> None:
        chunk = self.text[self.pos : self.pos + count]
        self.line += chunk.count("\n")
        self.pos += count

    def _long_bracket(self, start: int) -> Optional[Tuple[int, int]]:
        match = _LONG_BRACKET_OPEN.match(self.text, start)
        if not match:
            return None
        eq = match.group(1)
        close = "]" + eq + "]"
        end = self.text.find(close, match.end())
        if end == -1:
            self.errors.append(f"unterminated long bracket at line {self.line}")
            return (match.end(), self.length)
        return (match.end(), end + len(close))

    def _read_comment(self) -> Optional[Token]:
        # self.text[self.pos:self.pos+2] == '--'
        start_line = self.line
        bracket = self._long_bracket(self.pos + 2)
        if bracket:
            body_start, body_end = bracket
            body = self.text[body_start:body_end]
            self._advance(body_end - self.pos)
            if self.keep_comments:
                return Token("comment", body, start_line)
            return None
        end = self.text.find("\n", self.pos)
        if end == -1:
            end = self.length
        body = self.text[self.pos + 2 : end]
        self._advance(end - self.pos)
        if self.keep_comments:
            return Token("comment", body, start_line)
        return None

    def _read_string(self, quote: str) -> Token:
        start_line = self.line
        start = self.pos
        self._advance(1)
        while self.pos < self.length:
            ch = self.text[self.pos]
            if ch == "\\":
                self._advance(2)
                continue
            if ch == quote:
                self._advance(1)
                return Token("string", self.text[start:self.pos], start_line)
            if ch == "\n" and quote != "`":
                # Unterminated single-line string: recover at the newline.
                self.errors.append(f"unterminated string at line {start_line}")
                return Token("string", self.text[start:self.pos], start_line)
            self._advance(1)
        self.errors.append(f"unterminated string at line {start_line}")
        return Token("string", self.text[start:self.pos], start_line)

    def _read_long_string(self) -> Optional[Token]:
        bracket = self._long_bracket(self.pos)
        if not bracket:
            return None
        start_line = self.line
        body_start, body_end = bracket
        text = self.text[body_start:body_end]
        self._advance(body_end - self.pos)
        return Token("string", text, start_line)

    # ----------------------------------------------------------------- iterator
    def __iter__(self) -> Iterator[Token]:
        while self.pos < self.length:
            ch = self.text[self.pos]
            if ch == "\n" or ch == " " or ch == "\t" or ch == "\r" or ch == "\f" or ch == "\v":
                self.pos += 1
                if ch == "\n":
                    self.line += 1
                continue
            if ch == "-" and self.text.startswith("--", self.pos):
                token = self._read_comment()
                if token is not None:
                    yield token
                continue
            if ch == "[":
                token = self._read_long_string()
                if token is not None:
                    yield token
                    continue
            if ch in ("'", '"', "`"):
                yield self._read_string(ch)
                continue
            if ch.isdigit() or (ch == "." and self.pos + 1 < self.length and self.text[self.pos + 1].isdigit()):
                match = _NUMBER_RE.match(self.text, self.pos)
                if match and match.end() > self.pos:
                    text = match.group(0)
                    self._advance(len(text))
                    yield Token("number", text, self.line)
                    continue
            if ch.isalpha() or ch == "_" or ord(ch) > 127:
                match = _NAME_RE.match(self.text, self.pos)
                if match:
                    text = match.group(0)
                    self._advance(len(text))
                    kind = "keyword" if text in KEYWORDS else "name"
                    yield Token(kind, text, self.line)
                    continue
                # Non-ASCII identifier characters: consume defensively.
                self.pos += 1
                yield Token("name", ch, self.line)
                continue
            for op in _MULTI_OPS:
                if self.text.startswith(op, self.pos):
                    self._advance(len(op))
                    yield Token("op", op, self.line)
                    break
            else:
                if ch in _SINGLE_OPS or ch == "!" or ch == "\\" or ch == "@":
                    self.pos += 1
                    yield Token("op", ch, self.line)
                else:
                    # Unknown byte (or invalid UTF-8 replacement char).
                    self.errors.append(f"unexpected character {ch!r} at line {self.line}")
                    self.pos += 1
                    yield Token("op", ch, self.line)
        yield Token("eof", "", self.line)


def tokenize(text: str, *, keep_comments: bool = False) -> Tuple[List[Token], List[str]]:
    lexer = Lexer(text, keep_comments=keep_comments)
    tokens = list(lexer)
    return tokens, lexer.errors


@dataclass(slots=True)
class Node:
    kind: str
    children: List["Node"] = field(default_factory=list)
    value: Any = None
    line: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def add(self, child: Optional["Node"]) -> None:
        if child is not None:
            self.children.append(child)


def walk(node: Node, depth: int = 0) -> Iterator[Tuple[Node, int]]:
    yield node, depth
    for child in node.children:
        yield from walk(child, depth + 1)


@dataclass
class ParseResult:
    root: Node
    errors: List[str]
    lex_errors: List[str]
    token_count: int
    truncated: bool
    ok: bool

    @property
    def error_count(self) -> int:
        return len(self.errors) + len(self.lex_errors)


class ParseError(Exception):
    pass


_BLOCK_ENDERS = frozenset({"end", "else", "elseif", "until", "eof"})
_STATEMENT_STARTERS = frozenset(
    {
        "local", "function", "if", "for", "while", "repeat", "do", "return",
        "break", "continue", "goto", "::", "type", "export",
    }
)
_BIN_PRECEDENCE = {
    "or": (1, 1),
    "and": (2, 2),
    "<": (3, 3), ">": (3, 3), "<=": (3, 3), ">=": (3, 3), "~=": (3, 3), "==": (3, 3),
    "|": (4, 4),
    "~": (5, 5),
    "&": (6, 6),
    "<<": (7, 7), ">>": (7, 7),
    "..": (8, 7),  # right associative
    "+": (9, 9), "-": (9, 9),
    "*": (10, 10), "/": (10, 10), "//": (10, 10), "%": (10, 10),
    "^": (12, 11),  # right associative
}
_UNARY_OPS = frozenset({"-", "not", "#", "~"})
_MAX_DEPTH = 220


class Parser:
    """Recursive-descent parser producing a lightweight structural AST."""

    def __init__(
        self,
        tokens: Sequence[Token],
        *,
        max_nodes: int = 40000,
        max_errors: int = 64,
    ):
        self.tokens = tokens
        self.pos = 0
        self.errors: List[str] = []
        self.max_nodes = max_nodes
        self.max_errors = max_errors
        self.node_count = 0
        self.depth = 0
        self.truncated = False
        self.halt = False

    # ------------------------------------------------------------------ helpers
    @property
    def current(self) -> Token:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return self.tokens[-1]

    def peek(self, offset: int = 1) -> Token:
        idx = self.pos + offset
        if idx < len(self.tokens):
            return self.tokens[idx]
        return self.tokens[-1]

    def at(self, text: str) -> bool:
        return self.current.text == text and self.current.kind in ("op", "keyword")

    def at_name(self, text: str) -> bool:
        return self.current.kind == "name" and self.current.text == text

    def advance(self) -> Token:
        token = self.current
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return token

    def accept(self, text: str) -> bool:
        if self.at(text):
            self.advance()
            return True
        return False

    def _error(self, message: str) -> None:
        """Record a recoverable error.  Parsing never unwinds on bad syntax.

        Unwinding would throw away the partial AST of a multi-megabyte single
        statement, which is exactly the shape most virtualising obfuscators
        emit.  Instead the parser keeps going, producing ``Unknown`` nodes and
        eventually stopping when the node/error budget is exhausted.
        """
        if len(self.errors) < self.max_errors:
            self.errors.append(f"{message} at line {self.current.line}")
        elif not self.halt:
            self.halt = True

    def expect(self, text: str) -> bool:
        if self.accept(text):
            return True
        if self.current.kind == "eof":
            # End of (possibly truncated) input: close the construct silently so
            # the surrounding AST survives.
            self.truncated = True
            return True
        self._error(f"expected {text!r} but found {self.current.text!r}")
        return False

    def _new(self, kind: str, line: int = 0, value: Any = None) -> Node:
        self.node_count += 1
        if self.node_count > self.max_nodes:
            if not self.truncated:
                self.truncated = True
            self.halt = True
            return Node("Truncated", [], value, line or self.current.line)
        return Node(kind, [], value, line or self.current.line)

    # ------------------------------------------------------------------- entry
    def parse_chunk(self) -> Node:
        root = Node("Chunk", [], None, 1)
        guard = 0
        while self.current.kind != "eof" and not self.halt and guard < 500000:
            guard += 1
            try:
                statement = self.parse_statement()
                root.add(statement)
            except ParseError:
                self._synchronize()
                if self.truncated:
                    root.add(Node("Truncated", [], None, self.current.line))
                    break
            except RecursionError:
                self.errors.append("recursion limit reached")
                self._synchronize()
        return root

    def _synchronize(self) -> None:
        if self.current.kind == "eof":
            self.halt = True
            return
        start = self.pos
        while self.current.kind != "eof":
            token = self.current
            if token.text == ";" or (token.kind == "keyword" and token.text in _STATEMENT_STARTERS):
                if self.pos != start:
                    return
            self.advance()
            if self.current.kind == "eof":
                return

    # -------------------------------------------------------------- statements
    def parse_statement_group(self) -> Node:
        block = self._new("Block")
        guard = 0
        while self.current.kind != "eof" and not self.halt and guard < 200000:
            guard += 1
            if self.current.kind == "keyword" and self.current.text in _BLOCK_ENDERS:
                break
            try:
                statement = self.parse_statement()
            except ParseError:
                self._synchronize()
                if self.truncated:
                    break
                if self.current.kind == "eof":
                    break
                continue
            block.add(statement)
            if statement is not None and statement.kind == "Return":
                break
        return block

    def parse_statement(self) -> Optional[Node]:
        token = self.current
        text = token.text
        if token.kind == "op" and text == ";":
            self.advance()
            return None
        if token.kind == "op" and text == "::":
            self.advance()
            name = self.advance()
            self.accept("::")
            return self._new("Label", token.line, name.text)
        if token.kind == "keyword":
            if text == "local":
                return self.parse_local()
            if text == "function":
                return self.parse_function_statement()
            if text == "if":
                return self.parse_if()
            if text == "while":
                return self.parse_while()
            if text == "repeat":
                return self.parse_repeat()
            if text == "for":
                return self.parse_for()
            if text == "do":
                self.advance()
                body = self.parse_statement_group()
                self.expect("end")
                node = self._new("Do", token.line)
                node.add(body)
                return node
            if text == "return":
                self.advance()
                node = self._new("Return", token.line)
                if not self._at_block_end() and not self.at(";"):
                    expressions = self.parse_expression_list()
                    node.extra["count"] = len(expressions)
                    for expr in expressions:
                        node.add(expr)
                self.accept(";")
                return node
            if text == "break":
                self.advance()
                return self._new("Break", token.line)
            if text == "continue":
                self.advance()
                return self._new("Continue", token.line)
            if text == "goto":
                self.advance()
                label = self.advance()
                return self._new("Goto", token.line, label.text)
        if token.kind == "name":
            if text in ("type",) and self.peek().kind == "name" and self.peek(2).text in ("=", "<"):
                return self.parse_type_declaration()
            if text == "export" and self.peek().kind == "name" and self.peek().text == "type":
                self.advance()
                return self.parse_type_declaration()
        return self.parse_expression_statement()

    def _at_block_end(self) -> bool:
        return self.current.kind == "keyword" and self.current.text in _BLOCK_ENDERS

    def parse_type_declaration(self) -> Node:
        start = self.current
        self.advance()  # 'type'
        node = self._new("TypeDecl", start.line)
        if self.current.kind == "name":
            node.value = self.current.text
            self.advance()
        # Generic parameters: <T, U...>
        if self.at("<"):
            self._skip_balanced("<", ">")
        if self.accept("="):
            self._skip_type()
        self._skip_to_statement_end()
        return node

    def _skip_balanced(self, open_tok: str, close_tok: str) -> None:
        depth = 0
        guard = 0
        while self.current.kind != "eof" and guard < 10000:
            guard += 1
            if self.at(open_tok):
                depth += 1
            elif self.at(close_tok):
                depth -= 1
                self.advance()
                if depth <= 0:
                    return
                continue
            elif self.at(";"):
                return
            self.advance()

    def _skip_type(self) -> None:
        """Tolerantly skip a Luau type annotation."""
        stack: List[str] = []
        guard = 0
        start_line = self.current.line
        pairs = {"(": ")", "{": "}", "[": "]", "<": ">"}
        while self.current.kind != "eof" and guard < 20000:
            guard += 1
            token = self.current
            text = token.text
            if not stack and text in (",", ")", "=", ";"):
                return
            if not stack and token.kind == "keyword" and (
                text in _BLOCK_ENDERS or text in _STATEMENT_STARTERS or text == "do"
            ):
                return
            if not stack and token.line > start_line:
                # A type annotation never spans bare newlines outside brackets;
                # stopping here keeps the next statement from being swallowed.
                return
            if text in pairs:
                stack.append(pairs[text])
            elif stack and text == stack[-1]:
                stack.pop()
            elif text in (")", "}", "]") and not stack:
                return
            self.advance()

    def _skip_to_statement_end(self) -> None:
        while self.current.kind != "eof" and not self.at(";"):
            if self.current.kind == "keyword" and self.current.text in _STATEMENT_STARTERS:
                return
            if self.current.kind == "keyword" and self.current.text in _BLOCK_ENDERS:
                return
            self.advance()
        self.accept(";")

    def parse_local(self) -> Node:
        start = self.current
        self.advance()  # 'local'
        node = self._new("LocalAssign", start.line)
        if self.at("function"):
            self.advance()
            name = self.advance()
            node.kind = "LocalFunction"
            node.value = name.text
            node.add(self.parse_function_body())
            return node
        names: List[str] = []
        while True:
            if self.current.kind != "name":
                self._error("expected identifier in local declaration")
                break
            names.append(self.advance().text)
            if self.at(":"):
                self.advance()
                self._skip_type()
            if self.at("<"):  # Luau attribute: local x <const>
                self._skip_balanced("<", ">")
            if not self.accept(","):
                break
        node.extra["names"] = names
        if self.accept("="):
            expressions = self.parse_expression_list()
            node.extra["values"] = len(expressions)
            for expr in expressions:
                node.add(expr)
        return node

    def parse_function_statement(self) -> Node:
        start = self.current
        self.advance()  # 'function'
        node = self._new("FunctionDecl", start.line)
        path: List[str] = []
        is_method = False
        if self.current.kind == "name":
            path.append(self.advance().text)
        while self.at(".") and self.peek().kind == "name":
            self.advance()
            path.append(self.advance().text)
        if self.at(":") and self.peek().kind == "name":
            self.advance()
            path.append(self.advance().text)
            is_method = True
        node.value = ".".join(path)
        node.extra["is_method"] = is_method
        node.add(self.parse_function_body(is_method))
        return node

    def parse_function_body(self, is_method: bool = False) -> Node:
        node = self._new("FunctionExpr")
        node.extra["is_method"] = is_method
        if self.at("<"):
            self._skip_balanced("<", ">")
        if not self.expect("("):
            return node
        params: List[str] = []
        vararg = False
        while not self.at(")") and self.current.kind != "eof":
            if self.at("..."):
                self.advance()
                vararg = True
                if self.at(":"):
                    self.advance()
                    self._skip_type()
                break
            if self.current.kind == "name":
                params.append(self.advance().text)
                if self.at(":"):
                    self.advance()
                    self._skip_type()
            else:
                self._error("unexpected token in parameter list")
                self.advance()
            if not self.accept(","):
                break
        self.expect(")")
        if self.at(":"):
            self.advance()
            self._skip_type()
        node.extra["params"] = len(params)
        node.extra["vararg"] = vararg
        node.add(self.parse_statement_group())
        self.expect("end")
        return node

    def parse_if(self) -> Node:
        start = self.current
        self.advance()  # 'if'
        node = self._new("If", start.line)
        node.add(self.parse_expression())
        self.expect("then")
        node.add(self.parse_statement_group())
        branches = 0
        while self.at("elseif"):
            branches += 1
            self.advance()
            node.add(self.parse_expression())
            self.expect("then")
            node.add(self.parse_statement_group())
        if self.at("else"):
            self.advance()
            node.add(self.parse_statement_group())
        self.expect("end")
        node.extra["elseif_count"] = branches
        return node

    def parse_while(self) -> Node:
        start = self.current
        self.advance()
        node = self._new("While", start.line)
        node.add(self.parse_expression())
        self.expect("do")
        node.add(self.parse_statement_group())
        self.expect("end")
        return node

    def parse_repeat(self) -> Node:
        start = self.current
        self.advance()
        node = self._new("Repeat", start.line)
        node.add(self.parse_statement_group())
        self.expect("until")
        node.add(self.parse_expression())
        return node

    def parse_for(self) -> Node:
        start = self.current
        self.advance()
        first = self.advance() if self.current.kind == "name" else Token("name", "?", start.line)
        node = self._new("NumericFor" if self.at("=") else "GenericFor", start.line)
        node.value = first.text
        if self.accept("="):
            node.add(self.parse_expression())
            self.expect(",")
            node.add(self.parse_expression())
            if self.accept(","):
                node.add(self.parse_expression())
        else:
            names = 1
            if self.at(":"):
                self.advance()
                self._skip_type()
            while self.accept(","):
                if self.current.kind == "name":
                    self.advance()
                    names += 1
                if self.at(":"):
                    self.advance()
                    self._skip_type()
            node.extra["names"] = names
            self.expect("in")
            expressions = self.parse_expression_list()
            node.extra["iterators"] = len(expressions)
            for expr in expressions:
                node.add(expr)
        self.expect("do")
        node.add(self.parse_statement_group())
        self.expect("end")
        return node

    def parse_expression_statement(self) -> Node:
        start = self.current
        prefix = self.parse_suffixed_expression()
        if self.current.kind == "op" and self.current.text in (
            "=", ",", "+=", "-=", "*=", "/=", "//=", "%=", "^=", "..=", "&=", "|=",
        ):
            node = self._new("Assign", start.line)
            targets = [prefix]
            while self.accept(","):
                targets.append(self.parse_suffixed_expression())
            operator = self.advance().text
            node.extra["targets"] = len(targets)
            node.extra["compound"] = operator != "="
            for target in targets:
                node.add(target)
            for expr in self.parse_expression_list():
                node.add(expr)
            return node
        return self._new("CallStmt", start.line, None) if False else self._wrap_call(prefix, start)

    def _wrap_call(self, expr: Node, start: Token) -> Node:
        node = self._new("ExprStat", start.line)
        node.add(expr)
        return node

    # ------------------------------------------------------------- expressions
    def parse_expression_list(self) -> List[Node]:
        expressions = [self.parse_expression()]
        while self.accept(","):
            expressions.append(self.parse_expression())
        return expressions

    def parse_expression(self, limit: int = 0) -> Node:
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            self.depth -= 1
            self.truncated = True
            while self.current.kind != "eof" and not self.at(";"):
                if self.at(")"):
                    break
                self.advance()
            return self._new("TooDeep")
        try:
            return self._parse_expression_inner(limit)
        finally:
            self.depth -= 1

    def _parse_expression_inner(self, limit: int) -> Node:
        token = self.current
        if token.kind in ("keyword", "op") and token.text in _UNARY_OPS:
            self.advance()
            node = self._new("UnOp", token.line, token.text)
            node.add(self.parse_expression(11))
            return self._parse_binop_rhs(node, limit)
        prefix = self.parse_primary()
        return self._parse_binop_rhs(prefix, limit)

    def _parse_binop_rhs(self, left: Node, limit: int) -> Node:
        while True:
            token = self.current
            if token.kind not in ("op", "keyword"):
                return left
            precedence = _BIN_PRECEDENCE.get(token.text)
            if precedence is None:
                return left
            left_prec, right_prec = precedence
            if left_prec <= limit:
                return left
            self.advance()
            node = self._new("BinOp", token.line, token.text)
            node.add(left)
            right = self.parse_expression(right_prec)
            node.add(right)
            left = node

    def parse_primary(self) -> Node:
        token = self.current
        if token.kind == "number":
            self.advance()
            return self._new("Number", token.line, token.text)
        if token.kind == "string":
            self.advance()
            return self._new("String", token.line, token.text)
        if token.kind == "keyword":
            if token.text == "nil":
                self.advance()
                return self._new("Nil", token.line)
            if token.text == "true":
                self.advance()
                return self._new("True", token.line)
            if token.text == "false":
                self.advance()
                return self._new("False", token.line)
            if token.text == "function":
                self.advance()
                return self.parse_function_body()
            if token.text == "not":
                self.advance()
                node = self._new("UnOp", token.line, "not")
                node.add(self.parse_expression(11))
                return node
            if token.text == "if":  # Luau if-expression
                return self.parse_if_expression()
            self._error(f"unexpected keyword {token.text!r} in expression")
            self.advance()
            return self._new("Unknown")
        if token.kind == "op":
            if token.text == "...":
                self.advance()
                return self._new("Vararg", token.line)
            if token.text == "{":
                return self.parse_table()
            if token.text in ("(", "::", "!", "-"):
                return self.parse_suffixed_expression()
            self._error(f"unexpected token {token.text!r} in expression")
            self.advance()
            return self._new("Unknown")
        if token.kind == "name":
            return self.parse_suffixed_expression()
        if token.kind == "eof":
            self.truncated = True
            return self._new("Unknown")
        self.advance()
        return self._new("Unknown")

    def parse_if_expression(self) -> Node:
        start = self.current
        self.advance()  # 'if'
        node = self._new("IfExpr", start.line)
        node.add(self.parse_expression())
        self.expect("then")
        node.add(self.parse_expression())
        while self.at("elseif"):
            self.advance()
            node.add(self.parse_expression())
            self.expect("then")
            node.add(self.parse_expression())
        self.expect("else")
        node.add(self.parse_expression())
        return node

    def parse_table(self) -> Node:
        start = self.current
        self.advance()  # '{'
        node = self._new("Table", start.line)
        fields = 0
        hashed = 0
        array = 0
        while not self.at("}") and self.current.kind != "eof":
            if self.at("["):
                hashed += 1
                self.advance()
                node.add(self.parse_expression())
                self.expect("]")
                self.expect("=")
                node.add(self.parse_expression())
            elif self.current.kind == "name" and self.peek().text == "=":
                name = self.advance()
                self.advance()  # '='
                child = self._new("Field", name.line, name.text)
                child.add(self.parse_expression())
                node.add(child)
            else:
                array += 1
                node.add(self.parse_expression())
            fields += 1
            if not (self.accept(",") or self.accept(";")):
                break
        self.expect("}")
        node.extra["fields"] = fields
        node.extra["hashed"] = hashed
        node.extra["array"] = array
        return node

    def parse_suffixed_expression(self) -> Node:
        expr = self.parse_prefix_expression()
        while True:
            token = self.current
            if token.kind == "string":
                # Lua/Luau call sugar: f"text" / f`text`
                node = self._new("Call", token.line)
                node.add(expr)
                self._parse_call_arguments(node)
                expr = node
                continue
            if token.kind != "op":
                break
            if token.text == ".":
                self.advance()
                name = self.advance() if self.current.kind == "name" else Token("name", "?", token.line)
                node = self._new("Field", token.line, name.text)
                node.add(expr)
                expr = node
                continue
            if token.text == "[":
                self.advance()
                node = self._new("Index", token.line)
                node.add(expr)
                node.add(self.parse_expression())
                self.expect("]")
                expr = node
                continue
            if token.text == ":":
                self.advance()
                name = self.advance() if self.current.kind == "name" else Token("name", "?", token.line)
                node = self._new("MethodCall", token.line, name.text)
                node.add(expr)
                self._parse_call_arguments(node)
                expr = node
                continue
            if token.text == "(" or token.text == "{" or token.kind == "string":
                node = self._new("Call", token.line)
                node.add(expr)
                self._parse_call_arguments(node)
                expr = node
                continue
            if token.text == "::":  # Luau type assertion
                self.advance()
                self._skip_type()
                node = self._new("TypeAssert", token.line)
                node.add(expr)
                expr = node
                continue
            break
        return expr

    def _parse_call_arguments(self, node: Node) -> None:
        if self.at("("):
            self.advance()
            count = 0
            if not self.at(")"):
                for expr in self.parse_expression_list():
                    node.add(expr)
                    count += 1
            self.expect(")")
            node.extra["args"] = count
            return
        if self.at("{"):
            node.add(self.parse_table())
            node.extra["args"] = 1
            return
        if self.current.kind == "string":
            node.add(self.parse_primary())
            node.extra["args"] = 1
            return
        self._error("expected call arguments")
        node.extra["args"] = 0

    def parse_prefix_expression(self) -> Node:
        token = self.current
        if token.kind == "name":
            self.advance()
            return self._new("Name", token.line, token.text)
        if token.text == "(":
            self.advance()
            inner = self.parse_expression()
            self.expect(")")
            node = self._new("Paren", token.line)
            node.add(inner)
            return node
        if token.text == "...":
            self.advance()
            return self._new("Vararg", token.line)
        if token.text == "-" or token.text == "!" or token.text == "::":
            self.advance()
            node = self._new("UnOp", token.line, token.text)
            node.add(self.parse_expression(11))
            return node
        self._error(f"unexpected token {token.text!r} while parsing prefix expression")
        self.advance()
        return self._new("Unknown")


def parse_tokens(
    tokens: Sequence[Token],
    *,
    max_nodes: int = 120000,
    max_errors: int = 200,
    truncated_source: bool = False,
) -> ParseResult:
    """Parse an already-tokenised stream (the hot path used by training)."""
    parser = Parser(list(tokens) + [Token("eof", "", tokens[-1].line if tokens else 1)],
                    max_nodes=max_nodes, max_errors=max_errors)
    previous_limit = sys.getrecursionlimit()
    try:
        if previous_limit < 6000:
            sys.setrecursionlimit(6000)
        try:
            root = parser.parse_chunk()
        except RecursionError:
            parser.errors.append("recursion limit reached")
            root = Node("Chunk", [], None, 1)
    finally:
        if previous_limit < 6000:
            sys.setrecursionlimit(previous_limit)
    return ParseResult(
        root=root,
        errors=parser.errors,
        lex_errors=[],
        token_count=len(tokens),
        truncated=truncated_source or parser.truncated,
        ok=not parser.errors and not parser.truncated,
    )


def parse(
    text: str,
    *,
    max_bytes: int = 128 * 1024,
    max_nodes: int = 120000,
    max_errors: int = 200,
) -> ParseResult:
    """Parse *text*, returning a partial AST even when the source is broken."""
    truncated = len(text) > max_bytes
    source = text[:max_bytes] if truncated else text
    tokens, lex_errors = tokenize(source)
    result = parse_tokens(
        tokens,
        max_nodes=max_nodes,
        max_errors=max_errors,
        truncated_source=truncated,
    )
    result.lex_errors = list(lex_errors)
    result.ok = result.ok and not lex_errors
    return result
