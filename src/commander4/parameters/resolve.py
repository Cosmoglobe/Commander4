"""From the parameter tree as written to the complete tree the code reads.

`resolve_params` does three things, in this order:

  1. Check what is written against the registry (`parameters/spec/`): unknown keys, types and
     allowed values. No defaults are used yet.
  2. Apply the levels. Every band gets what is written on its experiment, and its own value wins,
     key by key through nested blocks such as `tod_processing`.
  3. Fill in the defaults, and fail for a required parameter that is missing.

Afterwards every key of the registry is present. `origins` records, for every value, where it
came from; `document.dump_resolved` prints it. A value that follows from other parameters when it
is not set (a default of None, such as a band's `lmax`) stays None here: the code that uses it
computes it.
"""
import copy
import difflib
import os

from pixell.bunch import Bunch

from commander4.parameters.bunch import as_bunch_recursive
from commander4.parameters.parse import DISABLED, merge, strip_disabled
from commander4.parameters.spec import RESOLVED, WRITTEN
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
    if entry.per_pol and isinstance(value, list):
        if len(value) != 2:
            raise ValueError(f"'{location}' is {value!r}, but must be one value or an [I, QU] pair.")
        values = value
    else:
        values = [value]
    # Without an explicit type, the type is that of the default (if there is one).
    expected = entry.type
    if expected is None and entry.choices is None and entry.default not in (REQUIRED, None):
        expected = type(entry.default)
    for single in values:
        if single is None:
            if entry.default is None:
                continue
            raise ValueError(f"'{location}' is {value!r}, which has an empty entry, "
                             "but needs a value.")
        if entry.choices is not None and single not in entry.choices:
            # In lower case, so that a wrong case (cg for CG) also finds its value.
            choices = {str(choice).lower(): choice for choice in entry.choices}
            close = difflib.get_close_matches(str(single).lower(), list(choices), n=1)
            hint = f" Did you mean '{choices[close[0]]}'?" if close else ""
            raise ValueError(f"'{location}' is {single!r}, which is not one of "
                             f"{list(entry.choices)}.{hint}")
        if expected is None:
            continue
        allowed = expected if isinstance(expected, tuple) else (expected,)
        if float in allowed:
            allowed += (int,)
        # bool is a subclass of int in Python, so it has to be told apart explicitly.
        if not isinstance(single, allowed) or (isinstance(single, bool) and bool not in allowed):
            names = " or ".join(kind.__name__ for kind in allowed)
            raise ValueError(f"'{location}' is {single!r}, but must be of type {names}.")


def check_written(block: dict, spec: dict | Switch, path: tuple, where: dict) -> None:
    """Check one block of the file against its registry block.

    Args:
        block, spec: The block as written, and its registry block.
        path: The names leading to the block, for error messages.
        where: The "file:line" of every key, from `load_params`.
    """
    if isinstance(spec, Switch):
        # The key `spec.on` decides which keys the block may hold, so it is checked first.
        on_path = path + (spec.on,)
        if spec.on not in block or block[spec.on] is DISABLED:
            raise ValueError(f"'{dotted(on_path)}' is required, but not set. It is one of "
                             f"{list(spec.cases)}.")
        on_entry = next(iter(spec.cases.values()))[spec.on]  # The same entry in every case.
        check_value(on_entry, block[spec.on],
                    f"{dotted(on_path)} ({where.get(on_path, 'unknown')})")
        spec = spec.cases[block[spec.on]]
    known = [key for key in spec if key not in (DOC, ANY_NAME)]
    for key, value in block.items():
        location = f"{dotted(path + (key,))} ({where.get(path + (key,), 'unknown')})"
        if key in spec and key != DOC:
            entry = spec[key]
        elif ANY_NAME in spec:
            entry = spec[ANY_NAME]
        else:
            close = difflib.get_close_matches(str(key), known, n=1)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            raise ValueError(f"Unknown parameter '{location}'.{hint} The parameters of "
                             f"'{dotted(path)}' are: {', '.join(known)}.")
        if value is DISABLED:
            continue
        if isinstance(entry, P):
            check_value(entry, value, location)
            continue
        if value is not None and not isinstance(value, dict):
            raise ValueError(f"'{location}' must be a block of parameters, not {value!r}.")
        check_written(value or {}, entry, path + (key,), where)


def apply_levels(written: dict) -> dict:
    """Give every band what is written on its experiment. The band's own value wins.

    Returns a new tree in which an experiment block holds only its bands, and every band block
    holds everything written for it, on the band or on its experiment.
    """
    tree = copy.deepcopy(written)
    experiments = tree.get("experiments")
    if isinstance(experiments, dict):
        for exp_name, experiment in experiments.items():
            if experiment is DISABLED:
                continue
            experiment = experiment or {}
            shared = {key: value for key, value in experiment.items() if key != "bands"}
            bands = {}
            raw_bands = experiment.get("bands")
            if isinstance(raw_bands, dict):
                for band_name, band in raw_bands.items():
                    if band is DISABLED:
                        bands[band_name] = DISABLED
                        continue
                    # A copy for every band, so that no two bands share a block.
                    bands[band_name] = copy.deepcopy(shared)
                    merge(bands[band_name], band or {})
            experiments[exp_name] = {"bands": bands}
    return tree


def fill_defaults(block: dict, spec: dict | Switch, path: tuple, where: dict,
                  origins: dict) -> dict:
    """One complete block: every key of `spec`, from `block` or else its default.

    Args:
        block, spec: The block after `apply_levels`, and its registry block.
        path: The names leading to the block.
        where: The "file:line" of every key as written, from `load_params`.
        origins: Filled with where each value came from: its "file:line", or "default".
    """
    if isinstance(spec, Switch):
        spec = spec.cases[block[spec.on]]
    filled = {}
    for key, entry in spec.items():
        key_path = path + (key,)
        if key == DOC:
            continue
        if key == ANY_NAME:
            for name, named_block in block.items():
                filled[name] = fill_defaults(named_block or {}, entry, path + (name,), where,
                                             origins)
        elif isinstance(entry, P):
            if key in block:
                filled[key] = block[key]
                # A band key that is not written on the band was written on its experiment:
                # ("experiments", exp, "bands", band, ...) -> ("experiments", exp, ...).
                if key_path in where:
                    origins[key_path] = where[key_path]
                elif (len(key_path) > 4 and key_path[0] == "experiments"
                      and key_path[2] == "bands"):
                    origins[key_path] = (where.get(key_path[:2] + key_path[4:], "unknown")
                                         + ", from the experiment")
                else:
                    origins[key_path] = "unknown"
            elif entry.default is REQUIRED:
                raise ValueError(f"'{dotted(key_path)}' is required, but not set. "
                                 f"It is: {entry.doc}")
            else:
                filled[key] = copy.deepcopy(entry.default)
                origins[key_path] = "default"
            if entry.path and isinstance(filled[key], str):
                filled[key] = os.path.expanduser(os.path.expandvars(filled[key]))
        else:
            filled[key] = fill_defaults(block.get(key) or {}, entry, key_path, where, origins)
    return filled


def resolve_params(written: dict, where: dict) -> tuple[dict, dict]:
    """The complete parameter tree, from the tree as written (`parse.load_params`).

    Args:
        written, where: The tree as written, and the "file:line" of every key.

    Returns:
        The resolved tree (nested dicts, every registry key present), and `origins`, which maps
        the path of every value to where it came from.
    """
    check_written(written, WRITTEN, (), where)
    tree = apply_levels(written)
    strip_disabled(tree)
    origins: dict[tuple, str] = {}
    tree = fill_defaults(tree, RESOLVED, (), where, origins)
    return tree, origins


def params_from_dict(written: dict) -> Bunch:
    """The parameters the code reads, from a parameter tree written as in a file.

    For tests, and for tools that read the parameters stored in a chain file. A run uses
    `resolve_params` itself, because it also writes the origins to params_resolved.yml.
    """
    return as_bunch_recursive(resolve_params(written, {})[0])
