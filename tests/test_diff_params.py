"""Tests for `c4-diff-params`, which compares the resolved parameters of two runs leaf by leaf.

They cover the tree comparison and both sources: a parameter file and a chain .h5 file.
"""

import copy

import h5py
import yaml

from commander4.parameters.document import dump_resolved
from commander4.parameters.parse import load_params
from commander4.parameters.resolve import resolve_params
from commander4.standalone_tools.diff_params import diff_params, read_resolved, _fmt
from param_fakes import BAND, BASE

RUN = {**BASE, "experiments": {"Exp": {**BAND, "bands": {"A": {"detectors": {"d": {}}}}}}}


def _markers(diffs, marker):
    """The paths that carry a given diff marker."""
    return {tuple(path) for m, path, _ in diffs if m == marker}


def test_changed_added_removed_scalars():
    a = {"general": {"keep": 1, "changed": 10, "only_a": True}}
    b = {"general": {"keep": 1, "changed": 20, "only_b": "x"}}
    diffs = diff_params(a, b)
    assert ("~", ("general", "changed"), "10 -> 20") in diffs
    assert _markers(diffs, "-") == {("general", "only_a")}
    assert _markers(diffs, "+") == {("general", "only_b")}
    # Unchanged values are never reported.
    assert all(path != ("general", "keep") for _, path, _ in diffs)


def test_a_block_in_one_tree_only_is_one_entry():
    diffs = diff_params({"blk": {"x": 1, "y": 2}}, {})
    assert diffs == [("-", ("blk",), "{...}")]


def test_a_list_is_one_value():
    assert diff_params({"v": [1, 2, 3]}, {"v": [1, 9]}) == [("~", ("v",), "[1, 2, 3] -> [1, 9]")]
    assert diff_params({"n": 128}, {"n": [384, 4]}) == [("~", ("n",), "128 -> [384, 4]")]


def test_identical_trees_have_no_diffs():
    tree = {"a": {"b": [1, {"c": True}]}, "d": None}
    assert diff_params(tree, tree) == []


def test_fmt_renders_yaml_flavoured_scalars():
    assert _fmt(True) == "true" and _fmt(False) == "false"
    assert _fmt(None) == "null"
    assert _fmt({}) == "{}" and _fmt([]) == "[]"
    assert _fmt(3e-05) == "3e-05"


def test_a_parameter_file_is_compared_resolved(tmp_path):
    """A band key written on the band or on its experiment, and a default written out or left
    out, give the same run, so the two files show no difference."""
    on_experiment = tmp_path / "a.yml"
    on_experiment.write_text(yaml.safe_dump(RUN))
    on_band = copy.deepcopy(RUN)
    on_band["experiments"]["Exp"]["bands"]["A"]["fwhm"] = on_band["experiments"]["Exp"].pop("fwhm")
    on_band["gibbs"] = {**RUN["gibbs"], "seed": 1995}  # The default, written out.
    (tmp_path / "b.yml").write_text(yaml.safe_dump(on_band))

    assert read_resolved(str(on_experiment))["gibbs"]["seed"] == 1995
    assert diff_params(read_resolved(str(on_experiment)), read_resolved(str(tmp_path / "b.yml"))) \
        == []


def test_a_chain_file_and_its_parameter_file_have_no_differences(tmp_path):
    parameter_file = tmp_path / "params.yml"
    parameter_file.write_text(yaml.safe_dump(RUN))
    h5_path = tmp_path / "chain.h5"
    with h5py.File(h5_path, "w") as f:
        f["metadata/parameter_file_as_string"] = dump_resolved(
            *resolve_params(*load_params(str(parameter_file))))

    assert diff_params(read_resolved(str(parameter_file)), read_resolved(str(h5_path))) == []


def test_a_chain_file_without_parameters_raises(tmp_path):
    h5_path = tmp_path / "bad.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("something_else", data=1)
    try:
        read_resolved(str(h5_path))
    except ValueError as err:
        assert "parameter_file_as_string" in str(err)
    else:
        raise AssertionError("expected ValueError for missing parameter dataset")
