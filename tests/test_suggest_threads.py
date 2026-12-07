"""Tests for `c4-suggest-threads`, which shares the CompSep threads out by SHT work."""

import copy
import re
import sys

import pytest
import yaml
from pixell.bunch import Bunch

from commander4.parameters.resolve import params_from_dict
from param_fakes import BAND, BASE
from commander4.standalone_tools.suggest_threads import (
    estimate_compsep_sht_work,
    main,
    suggest_compsep_thread_counts,
)


def _params_dict(num_threads: int | list[int] = 4) -> dict:
    params = {
        **copy.deepcopy(BASE),
        "components": {"CMB": {"component_class": "CMB", "polarization": "IQU", "lmax": 10}},
        "experiments": {"Example": {**BAND, "eval_nside": 1024, "bands": {
            "Low": {"eval_nside": 128, "polarization": "IQU", "detectors": {"detector": {}}},
            "High": {"detectors": {"detector": {}}},
        }}},
        "compsep": {
            "bands": {
                "Low": {"polarization": "IQU", "get_from": "tod"},
                "High": {"polarization": "I", "get_from": "tod"},
            },
            "cg_sampling_groups": {"amplitudes": {}},
        },
    }
    params["resources"]["compsep"]["num_threads"] = num_threads
    return params


def _thread_suggestion_params(num_threads: int | list[int] = 4) -> Bunch:
    return params_from_dict(_params_dict(num_threads))


def test_sht_work_uses_power_law_floor_and_spin_factor() -> None:
    assert estimate_compsep_sht_work(128, "I") == 1.0
    assert estimate_compsep_sht_work(512, "I") == 1.0
    assert estimate_compsep_sht_work(512, "QU") == 2.0
    assert estimate_compsep_sht_work(1024, "I") == pytest.approx(2.0**2.7)


def test_thread_suggestion_preserves_scalar_total_and_compsep_rank_order() -> None:
    suggestion = suggest_compsep_thread_counts(_thread_suggestion_params(num_threads=4))

    # Rank order is Low_I, High_I, Low_QU. The current scalar allocation totals 4 * 3 threads.
    assert suggestion == [1, 8, 3]
    assert sum(suggestion) == 12


def test_thread_suggestion_uses_sum_of_existing_list_as_default() -> None:
    suggestion = suggest_compsep_thread_counts(_thread_suggestion_params(num_threads=[2, 3, 7]))

    assert suggestion == [1, 8, 3]


def test_explicit_node_budget_caps_each_rank_at_one_node() -> None:
    suggestion = suggest_compsep_thread_counts(
        _thread_suggestion_params(), threads_per_node=4, num_nodes=2,
    )

    assert suggestion == [1, 4, 3]
    assert sum(suggestion) == 8
    assert max(suggestion) == 4


def test_thread_suggestion_rejects_budget_smaller_than_rank_count() -> None:
    with pytest.raises(ValueError, match="at least one thread per rank"):
        suggest_compsep_thread_counts(
            _thread_suggestion_params(), threads_per_node=1, num_nodes=1,
        )


def test_command_prints_thread_suggestion(tmp_path, monkeypatch, capsys) -> None:
    parameter_file = tmp_path / "params.yml"
    parameter_file.write_text(yaml.safe_dump(_params_dict(), sort_keys=False), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["c4-suggest-threads", str(parameter_file),
                                      "--compsep-threads-per-node", "4", "--compsep-nodes", "2"])

    assert main() == 0

    output = capsys.readouterr().out
    assert "CompSep SHT scaling:" in output
    assert "Suggested resources.compsep.num_threads: [1, 4, 3]" in output

    # `--set` changes the file's values, as for a run: one band less leaves two ranks.
    monkeypatch.setattr(sys, "argv", ["c4-suggest-threads", str(parameter_file),
                                      "--set", "compsep.bands.High=!disable"])
    assert main() == 0
    assert re.search(r"num_threads: \[\d+, \d+\]\n", capsys.readouterr().out)
