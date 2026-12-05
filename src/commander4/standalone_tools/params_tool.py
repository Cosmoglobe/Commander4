"""`c4-params`: look at parameter files and at the parameter registry, without starting a run.

    c4-params check    run.yml                 check a file exactly as a run would at startup
    c4-params resolve  run.yml                 print every value the run would use, with origins
    c4-params explain  experiments.<name>.tod_processing.corr_noise.cg.err_tol
    c4-params template                         print the reference file with every parameter
"""
import argparse

from commander4.parameters.document import dump_resolved, explain, template
from commander4.parameters.parse import load_params
from commander4.parameters.resolve import resolve_params


def main() -> int:
    """Run one `c4-params` command."""
    parser = argparse.ArgumentParser(prog="c4-params", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "resolve"):
        command = commands.add_parser(name)
        command.add_argument("parameter_file")
        command.add_argument("--set", action="append", default=[], metavar="PATH=VALUE")
    commands.add_parser("explain").add_argument("path")
    commands.add_parser("template")
    args = parser.parse_args()

    if args.command == "explain":
        print(explain(args.path))
    elif args.command == "template":
        print(template())
    else:
        written, where = load_params(args.parameter_file, tuple(args.set))
        tree, origins = resolve_params(written, where)
        if args.command == "resolve":
            print(dump_resolved(tree, origins))
        else:
            print(f"{args.parameter_file} is a valid parameter file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
