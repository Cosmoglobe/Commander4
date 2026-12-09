"""`c4-explain-param`: print the default and the explanation of a parameter, from the registry.

    c4-explain-param experiments.<name>.tod_processing.corr_noise.cg.err_tol
    c4-explain-param components.<name>.ThermalDust.beta
    c4-explain-param                  every parameter: the text of params/param_reference.yml
"""
import argparse
import sys

from commander4.parameters.document import explain, template


def main() -> int:
    """Print the registry entry of the parameter named on the command line, or of all."""
    parser = argparse.ArgumentParser(prog="c4-explain-param", description=__doc__.split("\n")[0])
    parser.add_argument("path", nargs="?",
                        help="The parameter or block, as written in a file. Names you choose "
                             "may be written as <name>.")
    args = parser.parse_args()
    try:
        print(template() if args.path is None else explain(args.path))
    except KeyError as error:  # No such parameter: the message names the legal ones.
        print(error.args[0], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
