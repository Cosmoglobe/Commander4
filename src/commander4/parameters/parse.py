"""Loading of Commander4 YAML parameter files.

The rules for combining files are:

  * `? !include <path>` pastes the keys of that file, a mapping, into the block it stands in, at
    the place of the line. Written so, the line is valid YAML: a key with a tag and no value. The
    path is relative to the file that holds the line, and may use `~` or environment variables.
  * A key written again below an include, or in a block of another file, merges with the
    earlier one: two blocks merge key by key, and a later value replaces an earlier one. An empty
    block (its lines commented out) keeps the block it would replace. A warning lists every
    replaced value. A block whose type key (`model`, `component_class`, `get_from`) changes
    replaces the earlier block instead.
  * A key written twice in the same block of one file is an error: as a rule, it is a copied
    block whose name was not changed.
  * `key: !disable` deletes the key and everything below it, also when its value came from an
    included file above it. The result is as if the key had never been written.
  * A file included in an experiment (an instrument file) may not set `tod_processing`, so that
    the run's choices are in a run file. A run file may include a shared base run file at its top.
  * `--set` values are merged last, by the same rules.
  * Any other YAML tag is an error.
"""

import logging
import os
import re

import yaml

logger = logging.getLogger(__name__)

# The keys that decide which other keys a block may hold (`Switch.on` in the registry). A block
# that gives one of them a new value replaces the earlier block instead of merging into it.
TYPE_KEYS = ("model", "component_class", "get_from")


class _Disabled:
    """The value of a key marked `!disable`, until `strip_disabled` removes the key.

    It replaces an included or experiment-level value like any other value.
    """
    def __deepcopy__(self, memo):  # `apply_levels` copies the tree, and must keep this object.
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


def _read_file(parameter_file: str, path: tuple, replaced: list[str],
               included_by: tuple[str, ...] = ()) -> dict:
    """Read one parameter file, and the files it includes, into nested dicts.

    Args:
        parameter_file: The file to read.
        path: Where its keys go in the full tree, as a tuple of names (`()` for the run file).
        replaced: Filled with every value that a later one replaces (see `merge`).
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
    try:
        root = loader.get_single_node()
        if not isinstance(root, yaml.MappingNode):
            raise ValueError(f"Parameter file {parameter_file} must contain a YAML mapping")
        return _build_tree(root, path, loader, replaced, included_by + (parameter_file,))
    except yaml.YAMLError as error:
        # Without `? `, an include line is not valid YAML, and PyYAML's message does not say why.
        for number, line in enumerate(text.splitlines(), start=1):
            code = line.split("#")[0]
            if "!include" in code and not re.search(r"\?\s+!include", code):
                raise ValueError(f"{parameter_file}:{number}: write an include as "
                                 "`? !include <path>`, with `? ` in front.") from error
        raise


def merge(old: dict, new: dict, replaced: list[str] | None = None, path: tuple = (),
          source: str = "") -> None:
    """Put the values of `new` into `old`, key by key through nested blocks.

    An empty YAML block (`None`, e.g. a heading whose lines were commented out) leaves an existing
    nested block untouched rather than wiping it out. A block that gives one of `TYPE_KEYS`
    another value replaces the old block as a whole.

    Args:
        old, new: The blocks. `old` is changed.
        replaced: If given, filled with a line "path  (source)" for every value of `old` that a
            different value of `new` replaces. Deleting a value with `!disable` is not listed.
        path: The names leading to `old`, for those lines.
        source: Where `new` was written, for those lines.
    """
    for key, value in new.items():
        if value is None and isinstance(old.get(key), dict):
            continue
        if isinstance(value, dict) and isinstance(old.get(key), dict) and all(
                old[key].get(type_key, value[type_key]) == value[type_key]
                for type_key in TYPE_KEYS if type_key in value):
            merge(old[key], value, replaced, path + (key,), source)
            continue
        if replaced is not None and old.get(key) not in (None, value) and value is not DISABLED:
            replaced.append(f"{'.'.join(map(str, path + (key,)))}  ({source})")
        old[key] = value


def _build_tree(node: yaml.Node, path: tuple, loader: ParamLoader, replaced: list[str],
                included_by: tuple[str, ...]):
    """Turn one YAML node into Python values. A mapping is read key by key, in written order."""
    if not isinstance(node, yaml.MappingNode):
        return loader.construct_object(node, deep=True)  # Rejects unknown tags itself.
    # A mapping is read here key by key, not by PyYAML, so its tag must be checked here.
    if node.tag != "tag:yaml.org,2002:map":
        raise yaml.constructor.ConstructorError(None, None, f"unknown tag {node.tag}",
                                                node.start_mark)
    block = {}
    written = set()  # The keys written in this block itself, not those of an included file.
    for key_node, value_node in node.value:
        if key_node.tag == "!include":
            if value_node.value != "":  # The value of a key would be dropped without a word.
                raise ValueError(f"{loader.name}:{key_node.start_mark.line + 1}: "
                                 "`? !include <path>` takes no value.")
            name = os.path.expanduser(os.path.expandvars(key_node.value))
            tree = _read_file(os.path.join(os.path.dirname(loader.name), name), path, replaced,
                              included_by)
            # A file included in an experiment describes the instrument; the run file chooses
            # what the TOD side does. The check looks through every block of the file.
            inner_blocks = [tree] if path[:1] == ("experiments",) else []
            while inner_blocks:
                inner = inner_blocks.pop()
                if "tod_processing" in inner:
                    raise ValueError(f"{name}: a file included in an experiment may not set "
                                     "tod_processing. What the TOD side does is a choice of the "
                                     "run: write it in a run file.")
                inner_blocks += [value for value in inner.values() if isinstance(value, dict)]
            merge(block, tree, replaced, path, os.path.basename(name))
            continue
        key = loader.construct_object(key_node)
        # A key written twice in one block is a copied block whose name was not changed, as a rule.
        if key in written:
            raise ValueError(f"{loader.name}:{key_node.start_mark.line + 1}: '{key}' is written "
                             "twice in the same block.")
        written.add(key)
        if value_node.tag == "!disable":
            value = DISABLED
        else:
            value = _build_tree(value_node, path + (key,), loader, replaced, included_by)
        merge(block, {key: value}, replaced, path, os.path.basename(loader.name))
    return block


def strip_disabled(block: dict) -> None:
    """Remove every key marked `!disable`, at any depth."""
    for key in [key for key, value in block.items() if value is DISABLED]:
        del block[key]
    for value in block.values():
        if isinstance(value, dict):
            strip_disabled(value)


def load_params(parameter_file: str, overrides: tuple[str, ...] = (),
                warnings: list[str] | None = None) -> dict:
    """Read a parameter file, the files it includes, and the `--set` values of the command line.

    Args:
        parameter_file: Path of the run's parameter file.
        overrides: Command-line values, each as "dotted.path=value". They win over the files.
        warnings: If given, the warning that lists every value replaced by a later one is added to
            it, instead of being logged. A run logs it once its loggers exist.

    Returns:
        The parameter tree exactly as written (nested dicts; no defaults). A key marked
        `!disable` holds `DISABLED`; `resolve_params` removes it, after a band has used it to
        remove a key of its experiment. Other callers use `strip_disabled`.
    """
    replaced = []
    tree = _read_file(parameter_file, (), replaced)

    for override in overrides:
        dotted, equals, text = override.partition("=")
        path = tuple(dotted.split("."))
        if not equals or "" in path:
            raise ValueError(f"Invalid --set override {override!r}: expected 'path.to.key=value'.")
        value = DISABLED if text.strip() == "!disable" else yaml.load(text, Loader=ParamLoader)
        for name in reversed(path):  # "a.b=1" becomes {"a": {"b": 1}}.
            value = {name: value}
        merge(tree, value, replaced, (), "command line")

    if replaced:
        message = ("These values are set more than once; the later value is used:\n  "
                   + "\n  ".join(replaced))
        if warnings is None:
            logger.warning(message)
        else:
            warnings.append(message)
    return tree
