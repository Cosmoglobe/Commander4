"""From the parameter file as written to the resolved tree (`resolve.py`): the check against the
registry, the override rule, the defaults and the derived values."""
import copy

import pytest

from commander4.parameters.document import dump_resolved
from commander4.parameters.parse import load_params
from commander4.parameters.resolve import apply_levels, check_written, resolve_params
from commander4.parameters.spec import WRITTEN


def _band(**keys) -> dict:
    return {"freq": 30.0, "eval_nside": 16, **keys}


def _written(experiment: dict | None = None, **bands) -> dict:
    """A tree as written: one experiment EXP with `experiment` keys and the given bands."""
    return {"experiments": {"EXP": {**(experiment or {}), "bands": bands or {"A": _band()}}}}


def _check(written: dict) -> None:
    """Only the check against the registry, which needs no required key."""
    check_written(written, WRITTEN, (), {})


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
    with pytest.raises(ValueError, match=r"Unknown parameter 'experiments.EXP.bands.A.fwmh "
                                         r"\(params.yml:6\)'. Did you mean 'fwhm'\?"):
        resolve_params(*load_params(str(tmp_path / "params.yml")))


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
        resolve_params(_written(A=band), {})


def test_an_int_is_accepted_for_a_float_and_none_where_the_default_is_none() -> None:
    _check(_written(A=_band(freq=30, lmax=None, scan_id_start=None)))


@pytest.mark.parametrize("value, ok", [(0.5, True), ([0.5, 1.0], True), ([0.5, 1.0, 2.0], False)])
def test_a_per_pol_value_is_one_number_or_an_I_QU_pair(value, ok: bool) -> None:
    written = {"components": {"cmb": {"component_class": "CMB", "Cl_prior": {"beta": value}}}}
    if ok:
        _check(written)
    else:
        with pytest.raises(ValueError, match=r"one value or an \[I, QU\] pair"):
            _check(written)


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
def _resolve(tmp_path, text: str = COMPLETE, overrides: tuple = ()) -> tuple[dict, dict]:
    (tmp_path / "params.yml").write_text(text)
    return resolve_params(*load_params(str(tmp_path / "params.yml"), overrides))


def test_every_key_gets_a_value_and_where_it_came_from(tmp_path) -> None:
    tree, origins = _resolve(tmp_path)

    band_path = ("experiments", "EXP", "bands", "A")
    gain = tree["experiments"]["EXP"]["bands"]["A"]["tod_processing"]["abs_gain"]
    assert gain["enabled"] is True and gain["mask_threshold"] == 0.5
    assert origins[band_path + ("freq",)] == "params.yml:22"
    assert origins[band_path + ("tod_processing", "abs_gain", "enabled")] == \
        "params.yml:20, from the experiment"
    assert origins[band_path + ("tod_processing", "abs_gain", "mask_threshold")] == "default"


def test_a_value_that_the_code_computes_stays_none(tmp_path) -> None:
    """A band's lmax, when not set, is 3*eval_nside - 1; the code that uses it computes it."""
    tree, origins = _resolve(tmp_path)

    assert tree["experiments"]["EXP"]["bands"]["A"]["lmax"] is None
    assert origins[("experiments", "EXP", "bands", "A", "lmax")] == "default"


def test_a_missing_required_key_is_named_with_its_explanation(tmp_path) -> None:
    with pytest.raises(ValueError, match=r"'experiments.EXP.bands.A.freq' is required.*SEDs"):
        _resolve(tmp_path, COMPLETE.replace("A: {freq: 30.0}", "A: {}"))


def test_a_command_line_value_wins_over_the_file(tmp_path) -> None:
    tree, origins = _resolve(tmp_path, overrides=("gibbs.num_iterations=5",
                                                  "experiments.EXP.bands.B.freq=70"))

    assert tree["gibbs"]["num_iterations"] == 5
    assert tree["experiments"]["EXP"]["bands"]["B"]["freq"] == 70
    assert origins[("gibbs", "num_iterations")] == "command line"


def test_the_resolved_file_reads_back_to_the_same_tree_without_defaults(tmp_path) -> None:
    tree, origins = _resolve(tmp_path)
    (tmp_path / "resolved.yml").write_text(dump_resolved(tree, origins))

    tree_again, origins_again = resolve_params(*load_params(str(tmp_path / "resolved.yml")))

    assert tree_again == tree
    assert all(origin.startswith("resolved.yml:") for origin in origins_again.values())
