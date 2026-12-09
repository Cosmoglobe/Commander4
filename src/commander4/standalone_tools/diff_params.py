"""`c4-diff-params`: show the differences between the parameters of two runs.

Each argument is a parameter file or a chain .h5 file, and the two kinds may be mixed. Both are
compared resolved, i.e. with includes, defaults and the band keys written on an experiment filled
in, as the run uses them. So a value moved from a band to its experiment is no difference, and a
default that one file writes out and the other leaves out is none either.
"""

import argparse
import logging
import sys

import h5py
import yaml

from commander4.parameters.parse import load_params
from commander4.parameters.resolve import dotted, resolve_params

PARAM_DATASET = "metadata/parameter_file_as_string"

# ANSI colours keyed by diff marker: '-' only in file1, '+' only in file2, '~' changed value.
COLOURS = {"-": "\033[31m", "+": "\033[32m", "~": "\033[33m", "reset": "\033[0m"}


def _decode(value) -> str:
    """Decode a scalar HDF5 string value (bytes / np.bytes_ / 0-d array) to a Python str."""
    if hasattr(value, "item") and not isinstance(value, (bytes, str)):
        value = value.item()
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def read_resolved(path: str) -> dict:
    """The resolved parameters of a run, from a chain .h5 file or from a parameter file.

    A chain file (told apart by its content, not its extension) holds them resolved already, as
    the text of params_resolved.yml. A parameter file is resolved here, as a run would.
    """
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            if PARAM_DATASET not in f:
                raise ValueError(f"'{path}' is an HDF5 file but has no '{PARAM_DATASET}' dataset.")
            return yaml.safe_load(_decode(f[PARAM_DATASET][()]))
    return resolve_params(load_params(path))


def _fmt(value) -> str:
    """One value as compact YAML-like text: true/false/null, [a, b], and {...} for a block."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, dict):
        return "{...}" if value else "{}"
    if isinstance(value, list):
        return "[" + ", ".join(_fmt(item) for item in value) + "]"
    return str(value)


def diff_params(a: dict, b: dict, path: tuple = (), out: list | None = None) -> list:
    """The differences between two parameter trees, as (marker, path, text) entries.

    '~' marks a value that differs, '-' a key only in `a`, and '+' a key only in `b`. A block that
    only one tree has is one entry, and a list is one value.
    """
    out = [] if out is None else out
    for key in a:
        if key not in b:
            out.append(("-", path + (key,), _fmt(a[key])))
        elif isinstance(a[key], dict) and isinstance(b[key], dict):
            diff_params(a[key], b[key], path + (key,), out)
        elif a[key] != b[key]:
            out.append(("~", path + (key,), f"{_fmt(a[key])} -> {_fmt(b[key])}"))
    for key in b:
        if key not in a:
            out.append(("+", path + (key,), _fmt(b[key])))
    return out


def main() -> int:
    """Print the differences between the two runs named on the command line."""
    parser = argparse.ArgumentParser(
        prog="c4-diff-params", description=__doc__.split("\n")[0],
        epilog="Exit status: 0 if identical, 1 if differences were found, 2 on error.",
    )
    parser.add_argument("file1", help="First run: a parameter file or a chain .h5 file.")
    parser.add_argument("file2", help="Second run: a parameter file or a chain .h5 file.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colour output.")
    args = parser.parse_args()
    logging.basicConfig(format="%(levelname)s: %(message)s")  # "WARNING: ..."

    try:
        d1 = read_resolved(args.file1)
        d2 = read_resolved(args.file2)
    except (OSError, ValueError, yaml.YAMLError) as err:
        print(f"c4-diff-params: error: {err}", file=sys.stderr)
        return 2

    diffs = diff_params(d1, d2)
    colour = sys.stdout.isatty() and not args.no_color
    c = COLOURS if colour else {k: "" for k in COLOURS}

    print(f"{c['-']}--- {args.file1}{c['reset']}")
    print(f"{c['+']}+++ {args.file2}{c['reset']}")
    if not diffs:
        print("The resolved parameters are identical.")
        return 0

    for marker, path, text in diffs:
        print(f"{c[marker]}{marker} {dotted(path)}: {text}{c['reset']}")
    print(f"\n{len(diffs)} difference{'s' if len(diffs) != 1 else ''}.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
