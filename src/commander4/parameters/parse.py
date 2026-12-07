"""Loading of Commander4 YAML parameter files.

The rules for combining files are:

  * `? !include <path>` puts the keys of that file, a mapping, into the block it stands in. Written
    so, the line is valid YAML: a key with a tag and no value. The path is relative to the file
    that holds the line, and may use `~` or environment variables (`$HOME`).
  * The keys written in a block replace those of the files it includes, key by key through
    nested blocks, wherever the include stands ("local beats included").
  * Otherwise a key may be written only once in a block, and two files included in one block may
    not set the same key.
  * `key: !disable` deletes the key and everything below it, also when its value came from an
    included file. The result is as if the key had never been written.
  * An included file may not set `tod_processing`, so that the run's choices are in the run file.
  * Any other YAML tag is an error.
"""

import importlib.metadata
import os
import re
import subprocess

import yaml

# The value of a key marked `!disable` while the tree is built and levels are applied. It replaces
# an included or experiment-level value like any other value, and every key that holds it is removed
# by `strip_disabled` (after `apply_levels` in C4, or inside `load_params(..., drop_disabled=True)`
# for callers that do not resolve levels).
class _Disabled:
    """Singleton marker for `!disable`; survives `copy.deepcopy` by identity."""
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self) -> str:
        return "!disable"


DISABLED = _Disabled()


class ParamLoader(yaml.SafeLoader):
    """PyYAML's safe loader with YAML 1.2 scalars (`1e6`, `off`, `010`).

    PyYAML follows YAML 1.1, in which a float needs a dot and a sign in the exponent (`1.0e+6`),
    unquoted `off`/`on`/`yes`/`no` become booleans, and leading-zero integers like `010` become
    octal. Here only `true`/`false` are booleans, bare leading-zero integers stay strings, `0b`/
    `0o`/`0x` integers remain integers, and `1e6` / `1.0e4` are floats.
    """


ParamLoader.yaml_implicit_resolvers = {
    first: [
        (tag, regexp) for tag, regexp in resolvers
        if tag not in ("tag:yaml.org,2002:bool", "tag:yaml.org,2002:int")
    ]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
ParamLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"),
)
ParamLoader.add_implicit_resolver(
    "tag:yaml.org,2002:int",
    re.compile(r"^(?:[-+]?(?:0|[1-9][0-9_]*)|[-+]?0b[0-1_]+|[-+]?0o[0-7_]+|[-+]?0x[0-9a-fA-F_]+)$"),
    list("-+0123456789"),
)
ParamLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?([0-9]+\.?[0-9]*|\.[0-9]+)[eE][-+]?[0-9]+$"), list("-+0123456789."))


def code_version() -> str:
    """The git commit of the C4 source in use, or else the version of the installed package.

    Call it on one rank only: it starts a `git` process.
    """
    try:
        result = subprocess.run(["git", "-C", os.path.dirname(__file__), "rev-parse", "HEAD"],
                                capture_output=True, text=True)
        if result.returncode == 0:
            return f"git {result.stdout.strip()}"
    except OSError:  # No git on this machine.
        pass
    return f"version {importlib.metadata.version('commander4')}"


def _read_file(parameter_file: str, path: tuple, where: dict[tuple, str],
               included_by: tuple[str, ...] = ()) -> dict:
    """Read one parameter file, and the files it includes, into nested dicts.

    Args:
        parameter_file: The file to read.
        path: Where its keys go in the full tree, as a tuple of names (`()` for the run file).
        where: Filled with the "file:line" that set each key.
        included_by: The files that included this one, to detect a circular include.
    """
    parameter_file = os.path.abspath(parameter_file)
    if parameter_file in included_by:
        chain = " -> ".join(included_by + (parameter_file,))
        raise ValueError(f"Circular !include chain in parameter files: {chain}")
    with open(parameter_file, encoding="utf-8") as handle:
        text = handle.read()
    loader = ParamLoader(text)
    # PyYAML's errors name this file (instead of "<unicode string>"); `_build_tree` uses it too.
    loader.name = parameter_file
    root = loader.get_single_node()
    if not isinstance(root, yaml.MappingNode):
        raise ValueError(f"Parameter file {parameter_file} must contain a YAML mapping")
    return _build_tree(root, path, loader, where, included_by + (parameter_file,))


def merge(old: dict, new: dict) -> None:
    """Put the values of `new` into `old`, key by key through nested blocks.

    An empty YAML block (`None`, e.g. a heading whose lines were commented out) leaves an existing
    nested block untouched rather than wiping it out.
    """
    for key, value in new.items():
        if value is None and isinstance(old.get(key), dict):
            continue
        if isinstance(value, dict) and isinstance(old.get(key), dict):
            merge(old[key], value)
        else:
            old[key] = value


def _build_tree(node: yaml.Node, path: tuple, loader: ParamLoader, where: dict[tuple, str],
                included_by: tuple[str, ...]):
    """Turn one YAML node into Python values, recording in `where` which line set each key."""
    if not isinstance(node, yaml.MappingNode):
        return loader.construct_object(node, deep=True)  # Rejects unknown tags itself.
    # A mapping is read here key by key, not by PyYAML, so its tag must be checked here.
    if node.tag != "tag:yaml.org,2002:map":
        raise yaml.constructor.ConstructorError(None, None, f"unknown tag {node.tag}",
                                                node.start_mark)

    # The included files are read first, so that a key written in this block replaces theirs
    # wherever the `? !include` stands.
    included = {}     # The keys of all files included in this block.
    included_at = {}  # The keys of each included file, by the position of its `? !include`.
    for index, (key_node, _) in enumerate(node.value):
        if key_node.tag == "!include":
            name = os.path.expanduser(os.path.expandvars(key_node.value))
            file_where = {}
            tree = _read_file(os.path.join(os.path.dirname(loader.name), name), path, file_where,
                              included_by)
            for key in tree:
                if key in included:
                    raise ValueError(f"'{'.'.join(map(str, path + (key,)))}' is set in two "
                                     f"included files: {where[path + (key,)]} and "
                                     f"{file_where[path + (key,)]}")
            included.update(tree)
            included_at[index] = tree
            where.update(file_where)

    # Then the block in the written order, with the keys of an included file at its `? !include`.
    block = {}
    line_of_key = {}
    for index, (key_node, value_node) in enumerate(node.value):
        if index in included_at:
            for key, value in included_at[index].items():
                block.setdefault(key, value)  # A key written above the include is there already.
            continue
        key = loader.construct_object(key_node)
        line = key_node.start_mark.line + 1
        if key in line_of_key:
            raise ValueError(f"'{'.'.join(map(str, path + (key,)))}' is set twice in "
                             f"{loader.name}: lines {line_of_key[key]} and {line}")
        line_of_key[key] = line
        # `included_by` ends with this file, so a longer chain means this file was included.
        if key == "tod_processing" and len(included_by) > 1:
            raise ValueError(f"{loader.name}:{line}: an included file may not set tod_processing. "
                             "What the TOD side does is a choice of the run: write it in the run "
                             "file.")
        if value_node.tag == "!disable":
            value = DISABLED
        else:
            value = _build_tree(value_node, path + (key,), loader, where, included_by)
        if value is None and isinstance(included.get(key), dict):
            block[key] = included[key]
            continue
        if isinstance(value, dict) and isinstance(included.get(key), dict):
            merge(included[key], value)  # Local beats included, key by key.
            value = included[key]
        block[key] = value
        where[path + (key,)] = f"{os.path.basename(loader.name)}:{line}"
    return block


def strip_disabled(block: dict) -> None:
    """Remove every key marked `!disable`, at any depth."""
    for key in [key for key, value in block.items() if value is DISABLED]:
        del block[key]
    for value in block.values():
        if isinstance(value, dict):
            strip_disabled(value)


def load_params(parameter_file: str, overrides: tuple[str, ...] = (), *,
                drop_disabled: bool = False) -> tuple[dict, dict]:
    """Read a parameter file, the files it includes, and the `--set` values of the command line.

    Args:
        parameter_file: Path of the run's parameter file.
        overrides: Command-line values, each as "dotted.path=value". They win over the files.
        drop_disabled: Remove `!disable` markers before returning. Left False for `resolve_params`,
            which keeps them through `apply_levels` so a band can `!disable` an experiment key;
            callers that do not resolve levels (such as simgen) pass True.

    Returns:
        The parameter tree exactly as written (nested dicts; no defaults), and `where`, which
        maps the path of every key (a tuple of names) to the "file:line" that set it.
    """
    where: dict[tuple, str] = {}
    tree = _read_file(parameter_file, (), where)

    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid --set override {override!r}: expected 'path.to.key=value'.")
        dotted, _, text = override.partition("=")
        path = tuple(dotted.split("."))
        if not dotted or any(part == "" for part in path):
            raise ValueError(f"Invalid --set override {override!r}: expected 'path.to.key=value'.")
        block = tree
        for depth, name in enumerate(path[:-1]):
            child = block.get(name)
            if child is None:
                child = {}
                block[name] = child
            elif not isinstance(child, dict):
                raise ValueError(f"Cannot apply --set '{dotted}': '{'.'.join(path[:depth + 1])}' "
                                 f"is {child!r}, not a block of parameters.")
            block = child
        if text.strip() == "!disable":
            block[path[-1]] = DISABLED
        else:
            block[path[-1]] = yaml.load(text, Loader=ParamLoader)
        where[path] = "command line"
    if drop_disabled:
        strip_disabled(tree)
    return tree, where
