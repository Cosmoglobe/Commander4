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
    check_written(written, WRITTEN, (), (), {})


# A complete parameter file: every required key, one experiment with two bands, one component.
COMPLETE = """\
gibbs: {num_iterations: 2}
resources: {tod: {num_threads: 1}, compsep: {num_threads: 1}}
output: {dir: out}
components:
  cmb: {component_class: CMB, params: {polarization: IQU, lmax: 40}}
experiments:
  EXP:
    experiment_id: general
    filelist: filelist.txt
    bad_data_bitmask: 1
    fwhm: 10.0
    polarization: IQU
    eval_nside: 16
    tod_processing:
      abs_gain: {enabled: true}
    bands:
      A: {freq: 30.0}
      B: {freq: 44.0, eval_nside: 32}
compsep:
  cg_sampling_groups: {amps: {}}
  bands:
    A: {get_from: EXP}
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
    written = {"components": {"cmb": {"component_class": "CMB",
                                      "params": {"Cl_prior_beta": value}}}}
    if ok:
        _check(written)
    else:
        with pytest.raises(ValueError, match=r"one value or an \[I, QU\] pair"):
            _check(written)


def test_the_keys_of_params_depend_on_the_component_class() -> None:
    dust = {"component_class": "ThermalDust", "params": {"T": 20.0, "beta": 1.5}}
    _check({"components": {"dust": dust}})
    cmb = {"component_class": "CMB", "params": {"T": 20.0}}
    with pytest.raises(ValueError, match="Unknown parameter 'components.cmb.params.T"):
        _check({"components": {"cmb": cmb}})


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
    assert origins[band_path + ("freq",)] == "params.yml:17"
    assert origins[band_path + ("tod_processing", "abs_gain", "enabled")] == \
        "params.yml:15, from the experiment"
    assert origins[band_path + ("tod_processing", "abs_gain", "mask_threshold")] == "default"


def test_derived_values_follow_from_other_parameters(tmp_path) -> None:
    tree, origins = _resolve(tmp_path)

    bands = tree["experiments"]["EXP"]["bands"]
    assert (bands["A"]["lmax"], bands["B"]["lmax"]) == (47, 95)  # 3*eval_nside - 1
    assert origins[("experiments", "EXP", "bands", "A", "lmax")] == "derived: 3*eval_nside - 1"
    # A compsep band takes these from its TOD band.
    assert tree["compsep"]["bands"]["A"]["polarization"] == "IQU"
    assert tree["compsep"]["bands"]["A"]["lmax"] == 47
    assert tree["components"]["cmb"]["params"]["Cl_prior_l_apod"] == 40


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
