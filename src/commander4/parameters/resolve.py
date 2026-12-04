"""From the parameter tree as written to the tree the code reads.

`resolve_params` does two things, in this order:

  1. Check what is written against the registry (`parameters/spec/`): unknown keys, types and
     allowed values.
  2. Apply the levels. Every band gets what is written on its experiment, and its own value wins,
     key by key through nested blocks such as `tod_processing`.
"""
import copy
import difflib

from commander4.parameters.parse import merge
from commander4.parameters.spec import RENAMED, WRITTEN
from commander4.parameters.spec_types import ANY_NAME, DOC, P, REQUIRED, Switch


def dotted(path: tuple) -> str:
    """The path of a key as one string, e.g. "experiments.PlanckHFI.bands"."""
    return ".".join(str(name) for name in path)


def check_value(entry: P, value, location: str) -> None:
    """Fail if `value` is not a legal value of the parameter `entry`."""
    if value is None:
        if entry.default is None:
            return
        raise ValueError(f"'{location}' is empty, but needs a value.")
    # An [I, QU] pair is checked value by value.
    values = value if entry.per_pol and isinstance(value, list) else [value]
    if entry.per_pol and len(values) not in (1, 2):
        raise ValueError(f"'{location}' is {value!r}, but must be one value or an [I, QU] pair.")
    # Without an explicit type, the type is that of the default (if there is one).
    expected = entry.type
    if expected is None and entry.choices is None and entry.default not in (REQUIRED, None):
        expected = type(entry.default)
    for single in values:
        if entry.choices is not None and single not in entry.choices:
            raise ValueError(f"'{location}' is {single!r}, which is not one of "
                             f"{list(entry.choices)}.")
        if expected is None or (entry.per_pol and single is None):
            continue
        allowed = expected if isinstance(expected, tuple) else (expected,)
        if float in allowed:
            allowed += (int,)
        # bool is a subclass of int in Python, so it has to be told apart explicitly.
        if not isinstance(single, allowed) or (isinstance(single, bool) and bool not in allowed):
            names = " or ".join(kind.__name__ for kind in allowed)
            raise ValueError(f"'{location}' is {single!r}, but must be of type {names}.")


def check_written(block: dict, spec: dict, path: tuple, pattern: tuple, where: dict) -> None:
    """Check one block of the file against its registry block.

    Args:
        block, spec: The block as written, and its registry block.
        path: The names leading to the block, for error messages.
        pattern: `path` with user-chosen names replaced by "*", for the `RENAMED` table.
        where: The "file:line" of every key, from `load_params`.
    """
    known = [key for key in spec if key not in (DOC, ANY_NAME)]
    for key, value in block.items():
        location = f"{dotted(path + (key,))} ({where.get(path + (key,), 'unknown')})"
        if key in spec and key != DOC:
            entry, key_pattern = spec[key], pattern + (key,)
        elif ANY_NAME in spec:
            entry, key_pattern = spec[ANY_NAME], pattern + ("*",)
        else:
            # An entry of RENAMED matches the end of the key's path.
            key_path = dotted(pattern + (key,))
            renamed = next((message for old, message in RENAMED.items()
                            if key_path == old or key_path.endswith("." + old)), None)
            if renamed is not None:
                raise ValueError(f"'{location}' is no longer a parameter: {renamed}.")
            close = difflib.get_close_matches(str(key), known, n=1)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            raise ValueError(f"Unknown parameter '{location}'.{hint} The parameters of "
                             f"'{dotted(path)}' are: {', '.join(known)}.")
        if isinstance(entry, P):
            check_value(entry, value, location)
            continue
        if isinstance(entry, Switch):
            if block.get(entry.on) not in entry.cases:
                raise ValueError(f"'{location}' needs '{entry.on}' to be one of "
                                 f"{list(entry.cases)}.")
            entry = entry.cases[block[entry.on]]
        if value is not None and not isinstance(value, dict):
            raise ValueError(f"'{location}' must be a block of parameters, not {value!r}.")
        check_written(value or {}, entry, path + (key,), key_pattern, where)


def apply_levels(written: dict) -> dict:
    """Give every band what is written on its experiment. The band's own value wins.

    Returns a new tree in which an experiment block holds only its bands and its `enabled`, and
    every band block holds everything written for it, on the band or on its experiment.
    """
    tree = copy.deepcopy(written)
    for exp_name, experiment in (tree.get("experiments") or {}).items():
        experiment = experiment or {}
        # `enabled` of an experiment switches off all its bands, whatever they say, so it is not
        # copied to them.
        shared = {key: value for key, value in experiment.items()
                  if key not in ("bands", "enabled")}
        bands = {}
        for band_name, band in (experiment.get("bands") or {}).items():
            # A copy for every band, so that no two bands share a block.
            bands[band_name] = copy.deepcopy(shared)
            merge(bands[band_name], band or {})
        tree["experiments"][exp_name] = {"bands": bands}
        if "enabled" in experiment:
            tree["experiments"][exp_name]["enabled"] = experiment["enabled"]
    return tree


def resolve_params(written: dict, where: dict) -> dict:
    """The parameter tree the code reads, from the tree as written (`parse.load_params`).

    Args:
        written, where: The tree as written, and the "file:line" of every key.
    """
    check_written(written, WRITTEN, (), (), where)
    return apply_levels(written)
