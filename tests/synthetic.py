"""Synthetic Luau generators used only by the test-suite.

Each "family" produces a distinct *structural* shape (dispatch loops, numeric
indexing, string tables, control-flow flattening).  Variants differ slightly so
the hierarchical classifier has something to learn.

Nothing here is pool of obfuscated output, and none of it is used to build the
models shipped in ``models/``.  It exists so the trainer, exporter and CLI can be
tested end-to-end without downloading any dataset.
"""

from __future__ import annotations

import random


def clean_source(seed: int, length: int = 40) -> str:
    rng = random.Random(seed)
    lines = ["local Module = {}", "local cache = {}", ""]
    for index in range(1, length):
        kind = rng.random()
        if kind < 0.3:
            lines.append(f"function handler{index}(value, extra)")
            lines.append(f"    if value == {index} then return extra or value end")
            lines.append("    return nil")
            lines.append("end")
        elif kind < 0.6:
            lines.append(f"local item{index} = {{name = 'item{index}', weight = {index % 7}}}")
        else:
            lines.append(f"Module.field{index} = function(a) return a + {index} end")
        lines.append("")
    lines.append("return Module")
    return "\n".join(lines)


def _vm_family(seed: int, variant: int) -> str:
    """Register/dictionary VM: a dispatch loop with indexed handlers."""
    rng = random.Random(seed)
    handlers = 6 + variant * 3
    parts = ["return(function(...)"]
    parts.append("local v={")
    for index in range(handlers):
        parts.append(f"'\\{100 + index:03d}\\{100 + index + variant:03d}\\{97 + index:03d}',")
    parts.append("}")
    parts.append("local o={}")
    for index in range(handlers):
        parts.append(f"o[{index * (variant + 1)}]=function(a,b)return (a+b)*{index + 1}end;")
    parts.append("local p=0")
    parts.append("while p<{} do".format(200 + variant * 40))
    parts.append("p=p+1")
    parts.append("local k=v[p]")
    parts.append("if k then")
    parts.append("local f=o[p%{}]".format(handlers))
    parts.append("if f then")
    for offset in range(4 + variant):
        parts.append(f"if p%{offset + 2}==0 then f(p,{offset})end")
    parts.append("end")
    parts.append("end")
    parts.append("end")
    parts.append("end)(...)")
    return "".join(parts)


def _flat_family(seed: int, variant: int) -> str:
    """Control-flow flattened state machine: nested if-else chains on a counter."""
    rng = random.Random(seed)
    parts = ["local s=0", "local r={}"]
    for index in range(60 + variant * 20):
        parts.append(f"if s=={index} then")
        parts.append(f"s={index + 1}")
        parts.append(f"r[{index % 11}]=(r[{index % 11}] or 0)+{index % 5}")
        parts.append(f"elseif s<{index + 1} then s=s+1")
        parts.append("end")
    parts.append("return r")
    return "\n".join(parts)


def _string_family(seed: int, variant: int) -> str:
    """Encoded-string heavy shape with table lookups."""
    rng = random.Random(seed)
    parts = ["local t={}"]
    for index in range(40 + variant * 10):
        encoded = "".join(f"\\{rng.randint(48, 122):03d}" for _ in range(8 + variant))
        parts.append(f't[{index}]="{encoded}"')
    parts.append("local function d(x) local o={} for i=1,#x do o[i]=string.char(x:byte(i)) end return table.concat(o) end")
    parts.append("for i=1,#t do t[i]=d(t[i]) end")
    parts.append("return t")
    return "\n".join(parts)


GENERATORS = {
    "vm": _vm_family,
    "flat": _flat_family,
    "string": _string_family,
}


def obfuscated_source(family: str, variant: int, seed: int) -> str:
    return GENERATORS[family](seed, variant)
