"""`c4-check-params`: check a parameter file without starting a run, and count its MPI tasks.

It makes the checks a run makes at start: against the registry (unknown keys, types, allowed and
required values), and the rules between parameters that need no data, such as those of the
sampling groups. A few rules are checked only where a run uses the value.
"""
import argparse
import os
import sys

import yaml

from commander4.parameters.bunch import as_bunch_recursive
from commander4.parameters.parse import load_params
from commander4.parameters.resolve import dotted, resolve_params
from commander4.parameters.bands import (SAMPLING_GROUP_SECTIONS, compsep_enabled,
                                          enabled_compsep_polbands, enabled_tod_bands)
from commander4.parameters.spec import RESOLVED
from commander4.parameters.spec_types import ANY_NAME, P, Switch


def missing_files(block: dict, spec: dict, path: tuple = ()) -> list[str]:
    """The input files named in a resolved block that do not exist, as "key: path" lines.

    The registry marks a file path with `path=True`. A relative path is taken from the current
    directory, as in a run. The output directory is left out: the run creates it.
    """
    missing = []
    for key, value in block.items():
        entry = spec[key] if key in spec else spec[ANY_NAME]
        if isinstance(entry, Switch):
            entry = entry.cases[value[entry.on]]
        if isinstance(entry, P):
            # `init_chain` may end in ":<iteration>", as `file_io/chain_restart.py` reads it.
            if path + (key,) == ("gibbs", "init_chain") and isinstance(value, str):
                directory, _, iteration = value.rpartition(":")
                if directory and iteration.isdigit():
                    value = directory
            # `init_from: none` is a word, not a file.
            if (entry.path and isinstance(value, str) and value != "none"
                    and path + (key,) != ("output", "dir") and not os.path.exists(value)):
                missing.append(f"{dotted(path + (key,))}: {value}")
        else:
            missing += missing_files(value, entry, path + (key,))
    return missing


def check_parameter_file(parameter_file: str, overrides: tuple[str, ...] = (),
                         check_paths: bool = False) -> tuple[str, list[str]]:
    """Check one parameter file, and fail with a ValueError at the first problem.

    Args:
        parameter_file: The run's parameter file.
        overrides: Values as "dotted.path=value", as `commander4 --set` takes them.
        check_paths: Also fail if an input file does not exist.

    Returns:
        The number of MPI tasks, as text, and the names of the sampling groups.
    """
    written, where = load_params(parameter_file, overrides)
    params_dict, _ = resolve_params(written, where)
    params = as_bunch_recursive(params_dict)

    tod_bands = enabled_tod_bands(params)
    polbands = enabled_compsep_polbands(params)
    if len(tod_bands) + len(polbands) == 0:
        raise ValueError("The parameter file has no TOD bands or CompSep polbands.")
    if compsep_enabled(params):  # As in a run: a TOD-only run does not read the sampling groups.
        from commander4.compsep.processing import read_sampling_groups
        read_sampling_groups(params)
    if check_paths:
        missing = missing_files(params_dict, RESOLVED)
        if len(missing) > 0:
            raise ValueError("These input files do not exist:\n  " + "\n  ".join(missing))

    # Every task beyond one per TOD band also goes to the TOD bands.
    tasks = (f"{'at least ' if tod_bands else ''}{len(tod_bands) + len(polbands)} = "
             f"{len(tod_bands)} TOD + {len(polbands)} CompSep")
    groups = [f"{section}.{name}" for section in SAMPLING_GROUP_SECTIONS
              for name in params.compsep[section]]
    return tasks, groups


def main() -> int:
    """Check the parameter file named on the command line."""
    parser = argparse.ArgumentParser(prog="c4-check-params", description=__doc__.split("\n")[0])
    parser.add_argument("parameter_file")
    parser.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                        help="Replace a value of the file, as `commander4 --set` does.")
    parser.add_argument("--check-paths", action="store_true",
                        help="Also check that the input files exist. Relative paths are taken "
                             "from the current directory, as in a run.")
    args = parser.parse_args()

    try:
        tasks, groups = check_parameter_file(args.parameter_file, tuple(args.set),
                                             args.check_paths)
    # A mistake in the file, or a missing included file: the message is enough.
    except (ValueError, OSError, yaml.YAMLError) as error:
        print(f"{args.parameter_file}: {error}", file=sys.stderr)
        return 1
    print(f"Valid parameter file: {args.parameter_file}")
    print(f"MPI tasks: {tasks}")
    print(f"Sampling groups: {', '.join(groups) if groups else 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
