"""`c4-resolve-params`: print every value a run of a parameter file would use.

The text is what a run writes to `<output dir>/params_resolved.yml`.
"""
import argparse
import logging
import sys

import yaml

from commander4.parameters.document import dump_resolved
from commander4.parameters.parse import load_params
from commander4.parameters.resolve import resolve_params


def main() -> int:
    """Print the resolved parameters of the file named on the command line."""
    parser = argparse.ArgumentParser(prog="c4-resolve-params", description=__doc__.split("\n")[0])
    parser.add_argument("parameter_file")
    parser.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                        help="Replace a value of the file, as `commander4 --set` does.")
    args = parser.parse_args()
    logging.basicConfig(format="%(levelname)s: %(message)s")  # "WARNING: ..."
    try:
        tree = resolve_params(load_params(args.parameter_file, tuple(args.set)))
    # A mistake in the file, or a missing included file: the message is enough.
    except (ValueError, OSError, yaml.YAMLError) as error:
        print(f"{args.parameter_file}: {error}", file=sys.stderr)
        return 1
    print(dump_resolved(tree))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
