"""Text produced from the parameter registry and from a resolved parameter tree.

    dump_resolved   the values a run uses, with the defaults marked (params_resolved.yml)
    template        the reference parameter file: every parameter, its default, its explanation
    explain         the registry entry of one parameter
"""
import textwrap
from dataclasses import replace

import yaml

from commander4.parameters.parse import ParamLoader
from commander4.parameters.spec import RESOLVED, WRITTEN
from commander4.parameters.spec_types import ANY_NAME, DOC, P, REQUIRED, Switch

INDENT = "  "
WIDTH = 100
REFERENCE_HEADER = """\
# Every parameter of a Commander4 parameter file, with its default and its explanation. REQUIRED
# marks a parameter without a default, and <name> a name of your choice. Written by
# `c4-explain-param` from the registry in src/commander4/parameters/spec/: change the registry,
# not this file."""


class _Dumper(yaml.SafeDumper):
    """PyYAML's safe writer, which quotes a text that either `yaml.safe_load` (YAML 1.1, which
    reads `off` as false) or `ParamLoader` (YAML 1.2, which reads `1e6` as a number) would read
    as another type. So the text of params_resolved.yml means the same to both readers."""


# The writer quotes a text that any of these patterns would read as a number or a boolean.
_Dumper.yaml_implicit_resolvers = {
    first: yaml.SafeLoader.yaml_implicit_resolvers.get(first, [])
    + ParamLoader.yaml_implicit_resolvers.get(first, [])
    for first in (set(yaml.SafeLoader.yaml_implicit_resolvers)
                  | set(ParamLoader.yaml_implicit_resolvers))
}


def _inline(value) -> str:
    """One value (or key) as YAML on one line, quoted where it would otherwise read back as
    another type, such as the text `off`."""
    text = yaml.dump(value, Dumper=_Dumper, default_flow_style=True, width=10000, sort_keys=False)
    return text.removesuffix("\n...\n").strip()


def dump_resolved(tree: dict, spec: dict = RESOLVED, depth: int = 0) -> str:
    """The resolved parameter tree as YAML. A value equal to its default has a `# default` comment.

    The text is a valid, complete parameter file: every band block holds all its settings, so
    reading it back gives the same run without any default or override being used.
    """
    if isinstance(spec, Switch):
        spec = spec.case(tree[spec.on])
    lines = []
    for key, value in tree.items():
        indent = INDENT * depth
        entry = spec[key] if key in spec else spec[ANY_NAME]
        if isinstance(entry, P):
            line = f"{indent}{_inline(key)}: {_inline(value)}"
            lines.append(f"{line:<50}  # default" if value == entry.default else line)
        elif value:
            lines.append(f"{indent}{_inline(key)}:")
            lines.append(dump_resolved(value, entry, depth + 1))
        else:
            lines.append(f"{indent}{_inline(key)}: {{}}")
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
            for choice in entry.cases:
                lines.append("")
                lines.append(f"{indent}{'<name>' if key == ANY_NAME else key}:")
                case = {**entry.case(choice), entry.on: replace(entry.entry, default=choice)}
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
            entry = {entry.on: entry.entry, **entry.cases}
        if name in entry and name not in (DOC, ANY_NAME):  # Those two are not parameters.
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
