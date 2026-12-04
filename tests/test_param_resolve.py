"""The check of a parameter file against the registry, and the override rule (`resolve.py`)."""
import copy

import pytest

from commander4.parameters.parse import load_params
from commander4.parameters.resolve import apply_levels, resolve_params


def _band(**keys) -> dict:
    return {"freq": 30.0, "eval_nside": 16, **keys}


def _written(experiment: dict | None = None, **bands) -> dict:
    """A tree as written: one experiment EXP with `experiment` keys and the given bands."""
    return {"experiments": {"EXP": {**(experiment or {}), "bands": bands or {"A": _band()}}}}


# --------------------------------------------------------------------------------------
# check_written
# --------------------------------------------------------------------------------------
def test_an_unknown_key_is_refused_with_its_place_and_a_suggestion(tmp_path) -> None:
    (tmp_path / "params.yml").write_text(
        "experiments:\n  EXP:\n    bands:\n      A:\n        freq: 30.0\n        fwmh: 10.0\n")
    with pytest.raises(ValueError, match=r"Unknown parameter 'experiments.EXP.bands.A.fwmh "
                                         r"\(params.yml:6\)'. Did you mean 'fwhm'\?"):
        resolve_params(*load_params(str(tmp_path / "params.yml")))


@pytest.mark.parametrize("written, message", [
    ({"tod_processing": {}}, "write it under experiments.<exp>.tod_processing"),
    (_written({"mapmaker": "bin"}), "experiments.EXP.mapmaker .*write it in tod_processing"),
    (_written(A=_band(abs_gain={"enabled": True})), "bands.A.abs_gain .*write it in tod_proc"),
    ({"components": {"dust": {"component_class": "ThermalDust", "params": {"nu0": 353.0}}}},
     "params.nu0 .*renamed to 'nu_ref'"),
])
def test_an_old_key_is_refused_with_what_to_write_instead(written: dict, message: str) -> None:
    with pytest.raises(ValueError, match="no longer a parameter") as err:
        resolve_params(written, {})
    assert err.match(message)


def test_any_band_key_may_be_written_on_the_experiment() -> None:
    resolve_params(_written({"freq": 30.0, "tod_processing": {"mapmaker": "CG"}}), {})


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
    resolve_params(_written(A=_band(freq=30, lmax=None, scan_id_start=None)), {})


@pytest.mark.parametrize("value, ok", [(0.5, True), ([0.5, 1.0], True), ([0.5, 1.0, 2.0], False)])
def test_a_per_pol_value_is_one_number_or_an_I_QU_pair(value, ok: bool) -> None:
    written = {"components": {"cmb": {"component_class": "CMB",
                                      "params": {"Cl_prior_beta": value}}}}
    if ok:
        resolve_params(written, {})
    else:
        with pytest.raises(ValueError, match=r"one value or an \[I, QU\] pair"):
            resolve_params(written, {})


def test_the_keys_of_params_depend_on_the_component_class() -> None:
    dust = {"component_class": "ThermalDust", "params": {"T": 20.0, "beta": 1.5}}
    resolve_params({"components": {"dust": dust}}, {})
    cmb = {"component_class": "CMB", "params": {"T": 20.0}}
    with pytest.raises(ValueError, match="Unknown parameter 'components.cmb.params.T"):
        resolve_params({"components": {"cmb": cmb}}, {})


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


@pytest.mark.parametrize("written", [
    _written({"enabled": False}),
    _written(A=_band(enabled=True)),
    {"components": {"cmb": {"enabled": True, "component_class": "CMB", "params": {}}}},
    {"compsep": {"enabled": False}},
])
def test_enabled_of_an_entry_names_disable_instead(written: dict) -> None:
    with pytest.raises(ValueError, match=r"enabled .*no longer a parameter.*!disable"):
        resolve_params(written, {})
