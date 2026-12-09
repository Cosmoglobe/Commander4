"""From the parameter file as written to the resolved tree (`resolve.py`): the check against the
registry, the override rule, the defaults and the derived values."""
import copy

import pytest
import yaml

from commander4.parameters.document import dump_resolved
from commander4.parameters.parse import TYPE_KEYS, load_params
from commander4.parameters.resolve import apply_levels, check_written, resolve_params
from commander4.parameters.spec import WRITTEN
from commander4.parameters.spec_types import Switch


def _band(**keys) -> dict:
    return {"freq": 30.0, "eval_nside": 16, **keys}


def _written(experiment: dict | None = None, **bands) -> dict:
    """A tree as written: one experiment EXP with `experiment` keys and the given bands."""
    return {"experiments": {"EXP": {**(experiment or {}), "bands": bands or {"A": _band()}}}}


def _check(written: dict) -> None:
    """Only the check against the registry, which needs no required key."""
    check_written(written, WRITTEN, ())


# A complete parameter file: every required key, one experiment with two bands, one component.
COMPLETE = """\
gibbs: {num_iterations: 2}
resources: {tod: {num_threads: 1}, compsep: {num_threads: 1}}
output: {dir: out}
components:
  cmb: {component_class: CMB, polarization: IQU, lmax: 40}
experiments:
  EXP:
    experiment_id: general
    filelist: filelist.txt
    bad_data_bitmask: 1
    fwhm: 10.0
    polarization: IQU
    eval_nside: 16
    band_unit: uK_RJ
    noise_prior_bounds: {fknee: [0.01, 100.0], alpha: [-4.5, -0.5]}
    noise_prior: {fknee: [10.0, .inf], alpha: [-2.7, .inf]}
    psd_fit_nu_min: 0.0
    psd_fit_nu_max: 10.0
    tod_processing:
      abs_gain: {enabled: true}
    bands:
      A: {freq: 30.0}
      B: {freq: 44.0, eval_nside: 32}
compsep:
  cg_sampling_groups: {amps: {}}
  bands:
    A: {get_from: tod, polarization: IQU}
"""


# --------------------------------------------------------------------------------------
# check_written
# --------------------------------------------------------------------------------------
def test_an_unknown_key_is_refused_with_its_place_and_a_suggestion(tmp_path) -> None:
    (tmp_path / "params.yml").write_text(
        "experiments:\n  EXP:\n    bands:\n      A:\n        freq: 30.0\n        fwmh: 10.0\n")
    with pytest.raises(ValueError, match=r"Unknown parameter 'experiments.EXP.bands.A.fwmh'. Did "
                                         r"you mean 'fwhm'\?"):
        resolve_params(load_params(str(tmp_path / "params.yml")))


def test_a_misspelled_value_gets_the_nearest_legal_one() -> None:
    with pytest.raises(ValueError, match=r"'cg', which is not one of .*Did you mean 'CG'\?"):
        _check(_written(A=_band(tod_processing={"mapmaker": "cg"})))


def test_any_band_key_may_be_written_on_the_experiment() -> None:
    _check(_written({"freq": 30.0, "tod_processing": {"mapmaker": "CG"}}))


@pytest.mark.parametrize("band, message", [
    (_band(eval_nside=True), "eval_nside.*must be of type int"),     # a bool is not an int
    (_band(eval_nside=16.0), "eval_nside.*must be of type int"),
    (_band(polarization="IU"), "polarization.*not one of"),
    (_band(freq=None), "freq.*is empty, but needs a value"),
    (_band(tod_processing="bin"), "tod_processing.*must be a block of parameters"),
])
def test_a_wrong_value_is_refused(band: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        resolve_params(_written(A=band))


def test_an_int_is_accepted_for_a_float_and_none_where_the_default_is_none() -> None:
    _check(_written(A=_band(freq=30, lmax=None, scan_id_start=None)))


@pytest.mark.parametrize("value, ok", [
    (0.5, True), ([0.5, 1.0], True), ([0.5], False), ([0.5, 1.0, 2.0], False),
])
def test_a_per_pol_value_is_one_number_or_an_I_QU_pair(value, ok: bool) -> None:
    written = {"components": {"cmb": {"component_class": "CMB", "Cl_prior": {"beta": value}}}}
    if ok:
        _check(written)
    else:
        with pytest.raises(ValueError, match=r"one value or an \[I, QU\] pair"):
            _check(written)


def test_per_pol_null_entry_is_only_allowed_when_parameter_default_is_none() -> None:
    # amplitude and l_apod default to None, so disabling one polarization with null is legal.
    _check({"components": {"cmb": {"component_class": "CMB",
                                   "Cl_prior": {"amplitude": [1e4, None], "l_apod": [None, 500]}}}})
    # beta and nu_ref do not allow None, so a partial null must be rejected.
    with pytest.raises(ValueError, match="is None, but must be of type"):
        _check({"components": {"cmb": {"component_class": "CMB",
                                       "Cl_prior": {"beta": [0.0, None]}}}})
    with pytest.raises(ValueError, match="is None, but must be of type"):
        _check({"components": {"dust": {"component_class": "ThermalDust",
                                        "nu_ref": [353.0, None]}}})


def test_the_keys_of_a_component_depend_on_its_class() -> None:
    dust = {"component_class": "ThermalDust", "T": 20.0, "beta": 1.5}
    _check({"components": {"dust": dust}})
    cmb = {"component_class": "CMB", "T": 20.0}
    with pytest.raises(ValueError, match="Unknown parameter 'components.cmb.T"):
        _check({"components": {"cmb": cmb}})
    # The class is checked first, since it decides the other keys.
    with pytest.raises(ValueError, match="Did you mean 'ThermalDust'"):
        _check({"components": {"dust": {**dust, "component_class": "Thermaldust"}}})
    with pytest.raises(ValueError, match="'components.dust.component_class' is required"):
        _check({"components": {"dust": {"T": 20.0}}})


# --------------------------------------------------------------------------------------
# apply_levels
# --------------------------------------------------------------------------------------
def test_every_band_gets_its_experiments_keys_and_its_own_win_key_by_key() -> None:
    written = _written(
        {"bad_data_bitmask": 1, "tod_processing": {"mapmaker": "bin",
                                                   "abs_gain": {"enabled": True, "from_iter": 2}}},
        A=_band(),
        B=_band(bad_data_bitmask=4, tod_processing={"abs_gain": {"from_iter": 3}}))

    experiment = apply_levels(written)["experiments"]["EXP"]

    assert list(experiment) == ["bands"]
    assert experiment["bands"]["A"]["bad_data_bitmask"] == 1
    assert experiment["bands"]["A"]["tod_processing"] == {
        "mapmaker": "bin", "abs_gain": {"enabled": True, "from_iter": 2}}
    assert experiment["bands"]["B"]["bad_data_bitmask"] == 4
    assert experiment["bands"]["B"]["tod_processing"] == {
        "mapmaker": "bin", "abs_gain": {"enabled": True, "from_iter": 3}}


def test_the_result_shares_no_block_with_its_input_or_between_bands() -> None:
    written = _written({"tod_processing": {"abs_gain": {"enabled": True}}}, A=_band(), B=_band())
    before = copy.deepcopy(written)

    bands = apply_levels(written)["experiments"]["EXP"]["bands"]
    bands["A"]["tod_processing"]["abs_gain"]["enabled"] = False

    assert written == before
    assert bands["B"]["tod_processing"]["abs_gain"]["enabled"] is True



# --------------------------------------------------------------------------------------
# fill_defaults, derive, and the resolved file
# --------------------------------------------------------------------------------------
def _resolve(tmp_path, text: str = COMPLETE, overrides: tuple = ()) -> dict:
    (tmp_path / "params.yml").write_text(text)
    return resolve_params(load_params(str(tmp_path / "params.yml"), overrides))


def test_every_key_gets_a_value(tmp_path) -> None:
    tree = _resolve(tmp_path)

    gain = tree["experiments"]["EXP"]["bands"]["A"]["tod_processing"]["abs_gain"]
    assert gain["enabled"] is True and gain["mask_threshold"] == 0.5


def test_a_value_that_the_code_computes_stays_none(tmp_path) -> None:
    """A band's lmax, when not set, is 3*eval_nside - 1; the code that uses it computes it."""
    tree = _resolve(tmp_path)

    assert tree["experiments"]["EXP"]["bands"]["A"]["lmax"] is None


def test_a_missing_required_key_is_named_with_its_explanation(tmp_path) -> None:
    with pytest.raises(ValueError, match=r"'experiments.EXP.bands.A.freq' is required.*SEDs"):
        _resolve(tmp_path, COMPLETE.replace("A: {freq: 30.0}", "A: {}"))


def test_a_command_line_value_wins_over_the_file(tmp_path) -> None:
    tree = _resolve(tmp_path, overrides=("gibbs.num_iterations=5",
                                         "experiments.EXP.bands.B.freq=70"))

    assert tree["gibbs"]["num_iterations"] == 5
    assert tree["experiments"]["EXP"]["bands"]["B"]["freq"] == 70


def test_the_resolved_file_reads_back_to_the_same_tree_and_marks_defaults(tmp_path) -> None:
    tree = _resolve(tmp_path, overrides=(
        "experiments.EXP.bands.B.transfer_function={model: Asymmetric, "
        "up: {model: SinglePole, tau_ms: 1}, down: {model: SinglePole, tau_ms: 2}}",))
    text = dump_resolved(tree)
    (tmp_path / "resolved.yml").write_text(text)

    assert resolve_params(load_params(str(tmp_path / "resolved.yml"))) == tree
    lines = [line.strip() for line in text.splitlines()]
    assert any(line.startswith("mask_threshold: 0.5") and line.endswith("# default")
               for line in lines)
    assert "freq: 30.0" in lines  # Written in the file, and not a default.
    assert "model: Asymmetric" in lines and "tau_ms: 2" in lines


def test_the_resolved_file_keeps_names_and_order(tmp_path) -> None:
    """Every name reads back as the text it is, with plain `yaml.safe_load` (which reads `off` as
    false) and with C4's reader (which reads `1e6` as a number), and the detectors keep their
    order."""
    tree = _resolve(tmp_path, overrides=(
        "experiments.EXP.bands.A.detectors={d1: {}, 'off': {}, '1e6': {}, d3: {gain: 2.0}}",))
    text = dump_resolved(tree)

    lines = [line.strip() for line in text.splitlines()]
    assert "'off':" in lines and "'1e6':" in lines
    band = yaml.safe_load(text)["experiments"]["EXP"]["bands"]["A"]
    assert list(band["detectors"]) == ["d1", "off", "1e6", "d3"]
    (tmp_path / "resolved.yml").write_text(text)
    assert resolve_params(load_params(str(tmp_path / "resolved.yml"))) == tree


def test_a_band_takes_or_replaces_its_experiments_transfer_function(tmp_path) -> None:
    """The block is a band key like any other. A band that names its own `model` replaces the
    experiment's T; keys of the experiment's model that its own model lacks are left out."""
    text = COMPLETE.replace(
        "    psd_fit_nu_max: 10.0\n",
        "    psd_fit_nu_max: 10.0\n    transfer_function: {model: SinglePole, tau_ms: 10.0}\n")
    bands = _resolve(tmp_path, text, overrides=(
        "experiments.EXP.bands.B.transfer_function={model: none}",))["experiments"]["EXP"]["bands"]

    assert bands["A"]["transfer_function"] == {"model": "SinglePole", "tau_ms": 10.0}
    assert bands["B"]["transfer_function"] == {"model": "none"}
    # Not written anywhere: none.
    assert _resolve(tmp_path)["experiments"]["EXP"]["bands"]["A"]["transfer_function"] == {
        "model": "none"}


def test_a_block_of_another_type_replaces_the_earlier_block(tmp_path) -> None:
    """A block whose `model` (or `component_class`, `get_from`) changes keeps none of the earlier
    block's keys: in the same place (a file, then `--set`) and from experiment to band."""
    text = COMPLETE.replace(
        "    psd_fit_nu_max: 10.0\n",
        "    psd_fit_nu_max: 10.0\n    transfer_function: {model: SinglePole, tau_ms: 10.0}\n")
    bands = _resolve(tmp_path, text, overrides=(
        "experiments.EXP.transfer_function={model: none}",))["experiments"]["EXP"]["bands"]
    assert bands["A"]["transfer_function"] == {"model": "none"}

    # The band's MultiPole does not take the experiment's SinglePole `tau_ms`, a number where
    # MultiPole needs a list: the missing key is an error at start.
    with pytest.raises(ValueError, match=r"B\.transfer_function\.tau_ms' is required"):
        _resolve(tmp_path, text, overrides=(
            "experiments.EXP.bands.B.transfer_function={model: MultiPole, amps: [0.8]}",))


def test_the_type_keys_of_the_loader_are_those_of_the_registry() -> None:
    """`parse.TYPE_KEYS` is written out by hand; it must name every `Switch.on`, and only those."""
    switch_keys, blocks = set(), [WRITTEN]
    while blocks:
        block = blocks.pop()
        if isinstance(block, Switch):
            switch_keys.add(block.on)
            blocks += list(block.cases.values())
        elif isinstance(block, dict):
            blocks += list(block.values())
    assert switch_keys == set(TYPE_KEYS)


def test_band_level_disable_clears_experiment_settings_and_rejects_typos(tmp_path) -> None:
    text = COMPLETE.replace(
        "      A: {freq: 30.0}",
        "      A:\n        freq: 30.0\n        tod_processing:\n          abs_gain: !disable",
    )
    tree = _resolve(tmp_path, text)

    # Band A cleared the experiment's abs_gain block and fell back to registry default (False);
    # Band B still inherits enabled: true from the experiment.
    bands = tree["experiments"]["EXP"]["bands"]
    assert bands["A"]["tod_processing"]["abs_gain"]["enabled"] is False
    assert bands["B"]["tod_processing"]["abs_gain"]["enabled"] is True

    # `--set ...=!disable` works at the band level too.
    tree_cli = _resolve(tmp_path, COMPLETE,
                           overrides=("experiments.EXP.bands.B.tod_processing.abs_gain=!disable",))
    assert tree_cli["experiments"]["EXP"]["bands"]["B"]["tod_processing"]["abs_gain"][
        "enabled"] is False

    # A misspelled key with `!disable` is still caught as an unknown parameter.
    bad = COMPLETE.replace(
        "      A: {freq: 30.0}",
        "      A:\n        freq: 30.0\n        tod_processing:\n          abs_gan: !disable",
    )
    with pytest.raises(ValueError, match="Unknown parameter.*abs_gan"):
        _resolve(tmp_path, bad)


def test_empty_band_block_preserves_experiment_settings(tmp_path) -> None:
    """Commenting out all lines under a band's sub-block keeps the experiment's block."""
    text = COMPLETE.replace(
        "      A: {freq: 30.0}",
        "      A:\n        freq: 30.0\n        tod_processing:\n          abs_gain:\n"
        "            # calibrate_against: sky",
    )
    tree = _resolve(tmp_path, text)

    assert tree["experiments"]["EXP"]["bands"]["A"]["tod_processing"]["abs_gain"]["enabled"] is True


def test_logging_level_off_resolves_as_string(tmp_path) -> None:
    text = COMPLETE.replace(
        "output: {dir: out}",
        "output:\n  dir: out\n  logging:\n    file:\n      level: off",
    )
    tree = _resolve(tmp_path, text)
    assert tree["output"]["logging"]["file"]["level"] == "off"


def test_a_value_on_the_experiment_that_no_band_receives_gives_a_warning(tmp_path,
                                                                         caplog) -> None:
    """Every band replaces the experiment's `eval_nside`, so it does nothing."""
    _resolve(tmp_path)
    assert "no effect" not in caplog.text  # Band A takes the experiment's value.

    text = COMPLETE.replace("      A: {freq: 30.0}", "      A: {freq: 30.0, eval_nside: 8}")
    tree = _resolve(tmp_path, text)

    assert tree["experiments"]["EXP"]["bands"]["A"]["eval_nside"] == 8
    assert ("'experiments.EXP.eval_nside' has no effect: every band of EXP sets its own value"
            in caplog.text)


def test_a_run_collects_the_warnings_instead_of_logging_them(tmp_path, caplog) -> None:
    """A run logs them once its loggers exist, and writes them into params_resolved.yml."""
    text = COMPLETE.replace("      A: {freq: 30.0}", "      A: {freq: 30.0, eval_nside: 8}")
    (tmp_path / "params.yml").write_text(text)
    warnings = []
    resolve_params(load_params(str(tmp_path / "params.yml"), ("gibbs.num_iterations=7",),
                               warnings), warnings)

    assert caplog.text == ""
    assert warnings[0].startswith("These values are set more than once")
    assert "gibbs.num_iterations  (command line)" in warnings[0]
    assert warnings[1].startswith("'experiments.EXP.eval_nside' has no effect")
