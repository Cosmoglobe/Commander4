"""Text produced from the parameter registry and from a resolved parameter tree.

    dump_resolved   the values a run uses, each with where it came from (params_resolved.yml)
    template        the reference parameter file: every parameter, its default, its explanation
    explain         the registry entry of one parameter
"""
import textwrap
from dataclasses import replace

import yaml

from commander4.parameters.spec import RESOLVED, WRITTEN
from commander4.parameters.spec_types import ANY_NAME, DOC, P, REQUIRED, Switch

INDENT = "  "
WIDTH = 100
REFERENCE_HEADER = """\
# Every parameter of a Commander4 parameter file, with its default and its explanation. REQUIRED
# marks a parameter without a default, and <name> a name of your choice. Written by
# `c4-explain-param` from the registry in src/commander4/parameters/spec/: change the registry,
# not this file."""


def _inline(value) -> str:
    """One value as YAML on one line."""
    text = yaml.safe_dump(value, default_flow_style=True, width=10000)
    return text.removesuffix("\n...\n").strip()


def dump_resolved(tree: dict, origins: dict, path: tuple = ()) -> str:
    """The resolved parameter tree as YAML, with the origin of every value as a comment.

    The text is a valid, complete parameter file: every band block holds all its settings, so
    reading it back gives the same run without any default or override being used.
    """
    lines = []
    for key, value in tree.items():
        indent = INDENT * len(path)
        # A block has no origin of its own; a parameter whose value is a mapping does.
        if isinstance(value, dict) and value and path + (key,) not in origins:
            lines.append(f"{indent}{key}:")
            lines.append(dump_resolved(value, origins, path + (key,)))
        else:
            entry = f"{indent}{key}: {_inline(value)}"
            origin = origins.get(path + (key,), "")
            lines.append(f"{entry:<50}  # {origin}" if origin else entry)
    return "\n".join(lines)


def _describe(entry: P) -> str:
    """The explanation of one parameter, with its legal values."""
    text = entry.doc
    if entry.choices is not None:
        text += f" One of: {', '.join(map(str, entry.choices))}."
    if entry.per_pol:
        text += " One value, or an [I, QU] pair."
    return text


def _comment(text: str, indent: str) -> list[str]:
    """`text` as YAML comment lines of at most WIDTH characters."""
    return textwrap.wrap(text, WIDTH, initial_indent=f"{indent}# ", subsequent_indent=f"{indent}# ")


def template(spec: dict = RESOLVED, depth: int = 0) -> str:
    """The reference parameter file: every parameter with its default and its explanation.

    A block that depends on a choice (such as a component, on its class) is shown once per choice.
    The text is a reference, not a file to run.
    """
    indent = INDENT * depth
    lines = [] if depth > 0 else REFERENCE_HEADER.splitlines()
    for key, entry in spec.items():
        if key == DOC:
            continue
        if isinstance(entry, P):
            default = "REQUIRED" if entry.default is REQUIRED else _inline(entry.default)
            lines += _comment(_describe(entry), indent)
            lines.append(f"{indent}{key}: {default}")
            continue
        if isinstance(entry, Switch):
            # One copy of the block per value of its key `entry.on`, which shows that value.
            for choice, case in entry.cases.items():
                lines.append("")
                lines.append(f"{indent}{'<name>' if key == ANY_NAME else key}:")
                case = {**case, entry.on: replace(case[entry.on], default=choice)}
                lines.append(template(case, depth + 1))
            continue
        lines.append("")
        if DOC in entry:
            lines += _comment(entry[DOC], indent)
        lines.append(f"{indent}{'<name>' if key == ANY_NAME else key}:")
        lines.append(template(entry, depth + 1))
    return "\n".join(lines)


def explain(dotted_path: str) -> str:
    """The registry entry of one parameter or block, as it may be written in a file, e.g.
    "experiments.<name>.tod_processing.corr_noise.cg.err_tol".

    Names chosen by the user are written as they would be in a file, or as "<name>". For a key of
    a component, give its class after the component name: "components.<name>.ThermalDust.beta".
    """
    entry = WRITTEN
    for name in dotted_path.split("."):
        if isinstance(entry, P):
            raise KeyError(f"'{dotted_path}': '{name}' is below a single parameter, not a block.")
        if isinstance(entry, Switch):
            # The block's keys depend on its key `entry.on`: that key or one of its values is next.
            entry = {entry.on: next(iter(entry.cases.values()))[entry.on], **entry.cases}
        if name in entry:
            entry = entry[name]
        elif ANY_NAME in entry:
            entry = entry[ANY_NAME]
        else:
            raise KeyError(f"'{name}' is not a parameter of this block. Its parameters are: "
                           f"{[key for key in entry if key != DOC]}")
    if isinstance(entry, P):
        default = "required" if entry.default is REQUIRED else f"default {_inline(entry.default)}"
        return f"{dotted_path} ({default})\n" + textwrap.fill(_describe(entry), WIDTH)
    if isinstance(entry, Switch):
        return f"{dotted_path}: depends on '{entry.on}'; one of {list(entry.cases)}."
    keys = ["<name>" if key == ANY_NAME else key for key in entry if key != DOC]
    return f"{dotted_path}: {entry.get(DOC, 'a block')}\nIts parameters: {', '.join(keys)}"
