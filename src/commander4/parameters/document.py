"""Text produced from the parameter registry.

    template        the reference parameter file: every parameter, its default, its explanation
    explain         the registry entry of one parameter
"""
import textwrap

import yaml

from commander4.parameters.spec import RESOLVED, WRITTEN
from commander4.parameters.spec_types import ANY_NAME, DOC, P, REQUIRED, Switch

INDENT = "  "
WIDTH = 100
REFERENCE_HEADER = """\
# Every parameter of a Commander4 parameter file, with its default and its explanation. REQUIRED
# marks a parameter without a default, and <name> a name of your choice. Written by
# `c4-params template` from the registry in src/commander4/parameters/spec/: change the registry,
# not this file."""


def _inline(value) -> str:
    """One value as YAML on one line."""
    text = yaml.safe_dump(value, default_flow_style=True, width=10000)
    return text.removesuffix("\n...\n").strip()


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

    A block that depends on a choice (such as a component's `params`) is shown once per choice.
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
            for choice, case in entry.cases.items():
                lines.append("")
                lines.append(f"{indent}{key}:   # when {entry.on} is {choice}")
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

    Names chosen by the user are written as they would be in a file, or as "<name>". In a
    component's `params`, give its class next: "components.<name>.params.ThermalDust.beta".
    """
    entry = WRITTEN
    for name in dotted_path.split("."):
        if isinstance(entry, Switch):
            entry = entry.cases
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
