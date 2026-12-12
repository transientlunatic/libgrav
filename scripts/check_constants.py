#!/usr/bin/env python3
"""Check every binding's copy of the physical constants against the Rust core.

`crates/grav/src/constants.rs` is the single source of truth.  Bindings that
cannot read it at run time (C header, Fortran module, Julia, R, WASM/TS and
the MATLAB example) carry literal copies; this script fails if any of them
differs from the Rust value.  Python reads the constants from the compiled
extension, and C++/Go use the C header, so they need no check here.

Run from the repository root:  python3 scripts/check_constants.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FLOAT = r"([0-9][0-9_]*\.?[0-9_]*(?:[eE][+-]?[0-9]+)?)"

# (file, {constant name in constants.rs: regex capturing the literal})
BINDINGS: list[tuple[str, dict[str, str]]] = [
    ("bindings/julia/include/grav.h", {
        "MSUN": rf"#define\s+GRAV_MSUN\s+{FLOAT}",
        "MSUN_LEGACY": rf"#define\s+GRAV_MSUN_LEGACY\s+{FLOAT}",
    }),
    ("bindings/julia/include/grav_binary.f90", {
        "MSUN": rf"grav_binary_MSUN\s*=\s*{FLOAT}_c_double",
        "MSUN_LEGACY": rf"grav_binary_MSUN_LEGACY\s*=\s*{FLOAT}_c_double",
    }),
    ("bindings/julia/src/Grav.jl", {
        "MSUN": rf"const\s+MSUN::Float64\s*=\s*{FLOAT}",
        "MSUN_LEGACY": rf"const\s+MSUN_LEGACY::Float64\s*=\s*{FLOAT}",
    }),
    ("bindings/r/R/grav.R", {
        "MSUN": rf"^MSUN\s*<-\s*{FLOAT}",
        "MSUN_LEGACY": rf"^MSUN_LEGACY\s*<-\s*{FLOAT}",
    }),
    ("bindings/wasm/js/libgrav.ts", {
        "MSUN": rf"export const MSUN: number = {FLOAT}",
        "MSUN_LEGACY": rf"export const MSUN_LEGACY: number = {FLOAT}",
    }),
    ("examples/matlab/example.m", {
        "MSUN": rf"^MSUN\s*=\s*{FLOAT};",
    }),
]


def to_float(literal: str) -> float:
    return float(literal.replace("_", ""))


def rust_constants() -> dict[str, float]:
    text = (ROOT / "crates/grav/src/constants.rs").read_text()
    return {
        name: to_float(value)
        for name, value in re.findall(rf"pub const (\w+): f64 = {FLOAT};", text)
    }


def main() -> int:
    truth = rust_constants()
    failures = []
    for rel, patterns in BINDINGS:
        text = (ROOT / rel).read_text()
        for name, pattern in patterns.items():
            m = re.search(pattern, text, re.MULTILINE)
            if m is None:
                failures.append(f"{rel}: no definition of {name} found")
                continue
            got = to_float(m.group(1))
            if got != truth[name]:
                failures.append(f"{rel}: {name} = {got!r}, Rust has {truth[name]!r}")
    if failures:
        print("Constants out of sync with crates/grav/src/constants.rs:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"ok: {sum(len(p) for _, p in BINDINGS)} constants in {len(BINDINGS)} files match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
