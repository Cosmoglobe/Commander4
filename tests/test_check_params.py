"""Tests for `c4-check-params`, which checks a parameter file without starting a run."""

import copy
import sys

import pytest
import yaml

from param_fakes import BAND, BASE
from commander4.standalone_tools import explain_param, resolve_params, suggest_threads
from commander4.standalone_tools.check_params import check_parameter_file, main


def _valid_params() -> dict:
    return {
        **copy.deepcopy(BASE),
        "components": {"CMB": {"component_class": "CMB", "polarization": "I", "lmax": 10}},
        "experiments": {"Example": {**BAND, "bands": {"Band": {"detectors": {"detector": {}}}}}},
        "compsep": {},
    }


def _write_params(tmp_path, params: dict, filename: str = "params.yml") -> str:
    parameter_file = tmp_path / filename
    parameter_file.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    return str(parameter_file)


def test_valid_file_reports_task_count_and_sampling_groups(tmp_path) -> None:
    params = _valid_params()
    params["compsep"] = {
        "bands": {"Band": {"get_from": "tod", "polarization": "I"}},
        "cg_sampling_groups": {"amplitudes": {}},
    }

    task_summary, groups = check_parameter_file(_write_params(tmp_path, params))

    assert task_summary == "at least 2 = 1 TOD + 1 CompSep"
    assert groups == ["cg_sampling_groups.amplitudes"]


def test_a_compsep_thread_list_of_the_wrong_length_is_refused(tmp_path) -> None:
    """One thread count per CompSep rank: an IQU band takes two ranks, so three counts is wrong."""
    params = _valid_params()
    params["experiments"]["Example"]["polarization"] = "IQU"
    params["compsep"] = {"bands": {"Band": {"get_from": "tod"}},
                         "cg_sampling_groups": {"amplitudes": {}}}
    params["resources"]["compsep"]["num_threads"] = [4, 4, 4]

    with pytest.raises(ValueError, match=r"'resources.compsep.num_threads' has 3 entries, but the "
                                         r"run has 2 CompSep ranks \(one per polband: \['Band I', "
                                         r"'Band QU'\]\)"):
        check_parameter_file(_write_params(tmp_path, params))

    params["resources"]["compsep"]["num_threads"] = [4, 4]
    assert check_parameter_file(_write_params(tmp_path, params))[0] == \
        "at least 3 = 1 TOD + 2 CompSep"


def test_command_prints_a_submission_ready_summary(tmp_path, monkeypatch, capsys) -> None:
    parameter_file = _write_params(tmp_path, _valid_params())
    monkeypatch.setattr(sys, "argv", ["c4-check-params", parameter_file])

    assert main() == 0

    output = capsys.readouterr().out
    assert f"Valid parameter file: {parameter_file}" in output
    assert "MPI tasks: at least 1 = 1 TOD + 0 CompSep" in output
    assert "Sampling groups: none" in output


@pytest.mark.parametrize("tool_main", [main, resolve_params.main, suggest_threads.main])
def test_command_prints_a_mistake_as_one_message(tool_main, tmp_path, monkeypatch,
                                                 capsys) -> None:
    """Every parameter tool reports a mistake in the file as one message, without a traceback."""
    parameter_file = _write_params(tmp_path, _valid_params())
    monkeypatch.setattr(sys, "argv", ["c4-tool", parameter_file, "--set", "gibbs.sead=1"])

    assert tool_main() == 1
    assert "Did you mean 'seed'?" in capsys.readouterr().err


def test_explain_param_prints_an_unknown_name_as_one_message(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["c4-explain-param", "gibbs.sead"])

    assert explain_param.main() == 1
    assert "'sead' is not a parameter of this block" in capsys.readouterr().err


def test_unknown_component_class_is_rejected(tmp_path) -> None:
    params = _valid_params()
    params["components"]["CMB"]["component_class"] = "NotAComponent"

    with pytest.raises(ValueError, match="NotAComponent"):
        check_parameter_file(_write_params(tmp_path, params))


def test_unimplemented_component_class_is_rejected(tmp_path) -> None:
    params = _valid_params()
    params["components"]["CMB"]["component_class"] = "TemplateComponent"

    with pytest.raises(ValueError, match="TemplateComponent.*not one of"):
        check_parameter_file(_write_params(tmp_path, params))


def test_polarized_radio_sources_are_rejected(tmp_path) -> None:
    """Point sources are intensity only (`PointSourcesComponent.legal_pols`)."""
    params = _valid_params()
    params["components"]["radio"] = {"component_class": "RadioSources", "polarization": "IQU",
                                     "template_path": "sources.dat", "nu_ref": 30.0}

    with pytest.raises(ValueError, match=r"'components.radio.polarization' is 'IQU'"):
        check_parameter_file(_write_params(tmp_path, params))


def test_unused_component_parameter_is_rejected(tmp_path) -> None:
    params = _valid_params()
    params["components"]["CMB"]["unused_setting"] = 1

    with pytest.raises(ValueError, match="unused_setting"):
        check_parameter_file(_write_params(tmp_path, params))


def test_unknown_reader_is_rejected_before_data_access(tmp_path) -> None:
    params = _valid_params()
    params["experiments"]["Example"]["experiment_id"] = "misspelled_reader"

    with pytest.raises(ValueError, match="misspelled_reader"):
        check_parameter_file(_write_params(tmp_path, params))


def test_sampling_group_unknown_keys_are_rejected(tmp_path) -> None:
    params = _valid_params()
    params["compsep"] = {
        "bands": {"Band": {"get_from": "tod"}},
        "cg_sampling_groups": {"amplitudes": {"not_a_setting": 1}},
    }

    with pytest.raises(ValueError, match="not_a_setting"):
        check_parameter_file(_write_params(tmp_path, params))


def test_a_missing_required_parameter_is_rejected(tmp_path) -> None:
    params = _valid_params()
    del params["gibbs"]["num_iterations"]

    with pytest.raises(ValueError, match="'gibbs.num_iterations' is required"):
        check_parameter_file(_write_params(tmp_path, params))


def test_empty_top_level_block_must_be_a_mapping(tmp_path) -> None:
    params = _valid_params()
    params["experiments"] = []

    with pytest.raises(ValueError, match="experiments.*must be a block of parameters"):
        check_parameter_file(_write_params(tmp_path, params))


def test_path_checks_are_optional_and_use_the_current_directory(tmp_path, monkeypatch) -> None:
    """Every registry key marked as a path is checked; the output directory is not."""
    params = _valid_params()
    params["experiments"]["Example"]["filelist"] = "input.txt"
    params["experiments"]["Example"]["bad_PIDs_path"] = "bad.npy"
    # Its directory is checked, without the iteration, after `$RUNS` is expanded.
    params["gibbs"]["init_chain"] = "$RUNS/old_run:5"
    parameter_file = _write_params(tmp_path, params)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNS", str(tmp_path))

    check_parameter_file(parameter_file, check_paths=False)
    with pytest.raises(ValueError, match="gibbs.init_chain: .*/old_run\n.*filelist: input.txt\n"
                                         ".*bad_PIDs_path: bad.npy"):
        check_parameter_file(parameter_file, check_paths=True)

    (tmp_path / "input.txt").write_text("", encoding="utf-8")
    (tmp_path / "bad.npy").write_text("", encoding="utf-8")
    (tmp_path / "old_run").mkdir()
    check_parameter_file(parameter_file, check_paths=True)


def test_a_file_without_work_is_rejected(tmp_path) -> None:
    params = _valid_params()
    params["experiments"]["Example"]["bands"] = {"Band": "!disable"}
    text = yaml.safe_dump(params, sort_keys=False).replace("'!disable'", "!disable")
    (tmp_path / "params.yml").write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="has no TOD bands or CompSep polbands"):
        check_parameter_file(str(tmp_path / "params.yml"))
