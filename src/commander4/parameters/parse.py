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
  * Any other YAML tag is an error.
"""

import os
import re

import yaml
from pixell.bunch import Bunch

from commander4.parameters.bunch import as_bunch_recursive

# The value of a key marked `!disable` while the tree is built. It replaces an included value like
# any other value, and every key that holds it is removed at the end (`_drop_disabled`).
DISABLED = object()


class ParamLoader(yaml.SafeLoader):
    """PyYAML's safe loader, which also reads `1e6`, `1e-6` and `1.0e4` as numbers.

    PyYAML follows YAML 1.1, in which a float needs a dot and a sign in the exponent
    (`1.0e+6`); without this, `1e6` and `1.0e4` would be read as text.
    """


ParamLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?([0-9]+\.?[0-9]*|\.[0-9]+)[eE][-+]?[0-9]+$"), list("-+0123456789."))


# TODO: Below is code for finding either the Commander4 PIP version number, or the git hash in case
# of an editable install. I don't want to introduce this code yet because I'm unsure about having
# tons of MPI tasks thrashing the file system just to get a git hash. Ideally this should be done
# only by the master rank.

# from importlib.metadata import version, PackageNotFoundError
# def get_version_info(package_name, script_location):
#     """
#     Retrieves a unique identifier for the current version of the package.
    
#     Priority:
#     1. Current Git Commit Hash (if running from a git repo/editable install).
#     2. Installed Package Version (if standard pip install).
#     3. "unknown"
#     """
    
#     # Helper function (without git dependency) which manually parses the `.git` folder to find the
#     # current git hash of Commander4.
#     def _get_git_hash(start_path):
#         # 1. Find the .git directory
#         root_path = os.path.abspath(start_path)
#         git_dir = None

#         while True:
#             possible_git = os.path.join(root_path, ".git")
#             if os.path.isdir(possible_git):
#                 git_dir = possible_git
#                 break
#             parent = os.path.dirname(root_path)
#             if parent == root_path: 
#                 return None
#             root_path = parent

#         # 2. Read HEAD
#         head_path = os.path.join(git_dir, "HEAD")
#         if not os.path.exists(head_path):
#             return None
            
#         with open(head_path, "r") as f:
#             head_content = f.read().strip()

#         # 3. Handle Detached HEAD (It's already a hash)
#         if not head_content.startswith("ref:"):
#             return head_content

#         # 4. Handle Branch Ref (Follow the path)
#         target_ref = head_content.split(" ", 1)[1] # e.g. "refs/heads/main"
        
#         # Check loose file
#         loose_ref_path = os.path.join(git_dir, target_ref)
#         if os.path.exists(loose_ref_path):
#             with open(loose_ref_path, "r") as f:
#                 return f.read().strip()

#         # Check packed-refs
#         packed_refs_path = os.path.join(git_dir, "packed-refs")
#         if os.path.exists(packed_refs_path):
#             with open(packed_refs_path, "r") as f:
#                 for line in f:
#                     if line.startswith("#") or not line.strip(): continue
#                     parts = line.split()
#                     if len(parts) >= 2 and parts[1] == target_ref:
#                         return parts[0]
                        
#         return None

#     # 1. Try to get the Git Hash (Editable / Dev Install)
#     git_hash = _get_git_hash(script_location)
#     if git_hash:
#         return f"git-{git_hash}"

#     # 2. Fallback to Pip Version (Standard Install)
#     try:
#         # Note: 'package_name' must match the name in pyproject.toml
#         return f"v{version(package_name)}"
#     except PackageNotFoundError:
#         pass

#     return "unknown"

def params_from_dict(params_dict: dict) -> Bunch:
    """Build the parameter ``Bunch`` used by Commander4 from an already-resolved dictionary."""
    params = as_bunch_recursive(params_dict)
    params.parameter_file_as_string = yaml.dump(params_dict, sort_keys=False)
    return params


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
    if re.search(r"^\s*!import\s", text, flags=re.MULTILINE):
        raise ValueError(f"In {parameter_file}: '!import <path>' is now '? !include <path>'")
    loader = ParamLoader(text)
    # PyYAML's errors name this file (instead of "<unicode string>"); `_build_tree` uses it too.
    loader.name = parameter_file
    root = loader.get_single_node()
    if not isinstance(root, yaml.MappingNode):
        raise ValueError(f"Parameter file {parameter_file} must contain a YAML mapping")
    return _build_tree(root, path, loader, where, included_by + (parameter_file,))


def _merge(old: dict, new: dict) -> None:
    """Put the values of `new` into `old`, key by key through nested blocks."""
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(old.get(key), dict):
            _merge(old[key], value)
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
        if value_node.tag == "!disable":
            value = DISABLED
        else:
            value = _build_tree(value_node, path + (key,), loader, where, included_by)
        if isinstance(value, dict) and isinstance(included.get(key), dict):
            _merge(included[key], value)  # Local beats included, key by key.
            value = included[key]
        block[key] = value
        where[path + (key,)] = f"{os.path.basename(loader.name)}:{line}"
    return block


def _drop_disabled(block: dict) -> None:
    """Remove every key marked `!disable`, at any depth."""
    for key in [key for key, value in block.items() if value is DISABLED]:
        del block[key]
    for value in block.values():
        if isinstance(value, dict):
            _drop_disabled(value)


def load_params(parameter_file: str) -> tuple[Bunch, dict, str]:
    """Load one YAML parameter file and the files it includes.

    Args:
        parameter_file: Path to the run's parameter file.

    Returns:
        The parameter ``Bunch``, the same tree as nested dicts, and that tree as YAML text.
    """
    params_dict = _read_file(parameter_file, (), {})
    _drop_disabled(params_dict)
    resolved_yaml = yaml.dump(params_dict, sort_keys=False)
    params = params_from_dict(params_dict)
    return params, params_dict, resolved_yaml
