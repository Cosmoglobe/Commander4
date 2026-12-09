"""The parameter file's top-level shape, and the quantities Commander4 derives from it.

Things here would otherwise fail late or silently: the MPI task counts that used to be stated and
are now computed, a band's lmax, and its noise priors. The check of a parameter file against the
registry is tested in test_param_resolve.py.

The polarity of `optimize` is pinned in test_cg_amplitude_sampling.py, next to the solver whose
behaviour it actually changes.
"""
import pytest
from pixell.bunch import Bunch

import numpy as np

from commander4.parameters.parse import load_params
from commander4.parameters.resolve import params_from_dict
from param_fakes import BAND, BASE, FILE_BAND
from commander4.tod.noise.psd import NoisePSDOof, NoisePSDWhite
from commander4.parameters.bands import (band_lmax, band_nside, check_run, compsep_band_source,
                                          compsep_enabled, enabled_compsep_polbands,
                                          enabled_tod_bands)


def _params(compsep_bands=(), tod_bands=(("BandA", 4), ("BandB", 2)), groups=True) -> Bunch:
    """The resolved parameters of one experiment, plus the compsep bands asked for.

    `groups` adds one CG sampling group, since compsep ranks are only allocated when there is
    something to sample. Pass `groups=False` for a run without any.
    """
    compsep = {"bands": {name: {"get_from": "tod", "polarization": pol}
                         for name, pol in compsep_bands}}
    if groups:
        compsep["cg_sampling_groups"] = {"amps": {}}
    return params_from_dict({**BASE, "compsep": compsep, "experiments": {"EXP": {
        **BAND, "polarization": "IQU",
        "bands": {name: {"band_weight": weight, "detectors": {"d1": {}}}
                  for name, weight in tod_bands}}}})


# --------------------------------------------------------------------------------------
# Derived MPI task counts
# --------------------------------------------------------------------------------------
def test_a_disabled_band_contributes_nothing(tmp_path):
    """`<name>: !disable` leaves a band out, also when its block is still written below the key."""
    (tmp_path / "params.yml").write_text(
        "experiments:\n"
        "  EXP:\n"
        "    bands:\n"
        "      BandA: {freq: 30.0}\n"
        "      BandB: !disable\n"
        "        freq: 44.0\n"
        "compsep:\n"
        "  cg_sampling_groups: {amps: {}}\n"
        "  bands:\n"
        "    BandA: {get_from: tod, polarization: IQU}\n"
        "    BandB: !disable\n")
    written = load_params(str(tmp_path / "params.yml"))
    written["experiments"]["EXP"].update({**BAND, "polarization": "IQU"})
    written["experiments"]["EXP"]["bands"]["BandA"]["detectors"] = {"d1": {}}
    params = params_from_dict({**BASE, **written})

    assert [band.band_name for band in enabled_tod_bands(params)] == ["BandA"]
    assert len(enabled_compsep_polbands(params)) == 2


def test_compsep_band_cannot_request_polarizations_the_tod_band_does_not_make():
    """Asking for QU from an I-only TOD band would hang in MPI_Recv and must fail at startup."""
    params = params_from_dict({**BASE,
        "experiments": {"EXP": {**BAND, "polarization": "I", "bands": {"BandA": {}}}},
        "compsep": {"cg_sampling_groups": {"amps": {}},
                    "bands": {"BandA": {"get_from": "tod", "polarization": "IQU"}}}})
    with pytest.raises(ValueError, match="produces only 'I'"):
        enabled_compsep_polbands(params)


@pytest.mark.parametrize("compsep_bands", [{}, {"BandA": FILE_BAND}])
def test_a_tod_band_needs_the_compsep_band_of_its_name_to_take_its_map(compsep_bands):
    """MPI pairs a TOD band with the CompSep band of the same name: without one the run fails in
    `init_mpi`, and with a file band of that name it waits forever."""
    params = params_from_dict({**BASE,
        "experiments": {"EXP": {**BAND, "bands": {"BandA": {"detectors": {"d1": {}}}}}},
        "compsep": {"cg_sampling_groups": {"amps": {}},
                    "bands": {"Map": FILE_BAND, **compsep_bands}}})
    with pytest.raises(ValueError, match=r"needs 'compsep.bands.BandA' with `get_from: tod`"):
        check_run(params)
    # Without CompSep the TOD band needs no CompSep band.
    params.compsep.cg_sampling_groups = Bunch()
    assert [band.band_name for band in check_run(params)[0]] == ["BandA"]


@pytest.mark.parametrize("compsep_band, polbands", [
    ({"get_from": "tod"}, [("BandA", "I"), ("BandA", "QU")]),  # The TOD band's IQU.
    ({"get_from": "tod", "polarization": "I"}, [("BandA", "I")]),  # Narrowed to I.
])
def test_a_tod_band_in_compsep_takes_the_polarization_of_its_tod_band(compsep_band, polbands):
    params = params_from_dict({**BASE,
        "experiments": {"EXP": {**BAND, "polarization": "IQU", "bands": {"BandA": {}}}},
        "compsep": {"cg_sampling_groups": {"amps": {}}, "bands": {"BandA": compsep_band}}})
    assert [(p.band_name, p.pol) for p in enabled_compsep_polbands(params)] == polbands


def test_compsep_band_keys_depend_on_get_from():
    """A TOD band takes no file-band keys, and a file band must describe its map."""
    with pytest.raises(ValueError, match="Unknown parameter 'compsep.bands.BandA.fwhm"):
        params_from_dict({**BASE, "compsep": {"bands": {
            "BandA": {"get_from": "tod", "fwhm": 30.0}}}})
    without_freq = {key: value for key, value in FILE_BAND.items() if key != "freq"}
    with pytest.raises(ValueError, match="'compsep.bands.Map.freq' is required"):
        params_from_dict({**BASE, "compsep": {"bands": {"Map": without_freq}}})


def test_tod_band_without_detectors_is_rejected():
    params = params_from_dict({**BASE, "experiments": {"EXP": {
        **BAND, "detectors": {}, "bands": {"BandA": {}}}}})
    with pytest.raises(ValueError, match="has no detectors"):
        enabled_tod_bands(params)


def test_band_nside_reads_fits_header_when_file_band_omits_eval_nside(tmp_path):
    """`_validate_component_lmax` and MCMC mask loading share `band_nside` for file bands."""
    import healpy as hp
    from commander4.compsep.processing import _validate_component_lmax
    from commander4.sky.comp_list import CompList

    fits_path = tmp_path / "map.fits"
    hp.write_map(fits_path, np.zeros(hp.nside2npix(8), dtype=np.float32), overwrite=True)
    params = params_from_dict({**BASE,
        "components": {"cmb": {"component_class": "CMB", "polarization": "I", "lmax": 20}},
        "compsep": {"bands": {"Map": {**FILE_BAND, "signal_map": {
            "path": str(fits_path), "dataset_names": ["I_STOKES", None, None]}}}}})
    assert band_nside(params.compsep.bands.Map) == 8
    _validate_component_lmax(CompList.init_from_params(params), params)


def test_without_a_sampling_group_the_run_is_tod_only():
    """Compsep ranks exist to run sampling groups; without one they would sample nothing.

    Allocating them anyway reserves nodes and memory just to forward maps and evaluate a
    chi-squared, when TOD-only reaches the same fixed sky model on its own.
    """
    bands = (("BandA", "IQU"), ("BandB", "IQU"))
    assert compsep_enabled(_params(compsep_bands=bands)) is True
    assert len(enabled_compsep_polbands(_params(compsep_bands=bands))) == 4
    assert compsep_enabled(_params(compsep_bands=bands, groups=False)) is False
    assert enabled_compsep_polbands(_params(compsep_bands=bands, groups=False)) == ()

    # An empty section holds no group; an MCMC group alone is enough, also written empty.
    params = _params(compsep_bands=bands, groups=False)
    params.compsep.cg_sampling_groups = Bunch()
    assert compsep_enabled(params) is False
    params.compsep.mcmc_sampling_groups = Bunch(specind=None)
    assert compsep_enabled(params) is True


def test_the_wrong_task_count_error_names_every_term():
    """The 'wrong mpirun -n' message must be actionable without hand-counting bands."""
    import commander4.diagnostics.log  # noqa: F401  -- registers the SUMMARY/VERBOSE levels.
    from commander4.mpi.setup import init_mpi

    params = _params(compsep_bands=(("BandA", "IQU"),))
    with pytest.raises(RuntimeError, match=r"needs at least 4 = 2 TOD \+ 2 CompSep MPI tasks"):
        init_mpi(params)


# --- band lmax ------------------------------------------------------------------------------
# A band's lmax is the ceiling on what any component can be fitted against; C3 states it per band
# (BAND_LMAX) and so do we, with the full HEALPix bandlimit as the fallback.

def test_band_lmax_is_the_bands_own_or_the_full_healpix_bandlimit():
    """3*nside-1 is everything a map at this resolution can carry, so nothing is left unconstrained
    merely by the band's own lmax."""
    assert band_lmax(Bunch(lmax=None), 64) == 191
    assert band_lmax(Bunch(lmax=None), 512) == 1535
    assert band_lmax(Bunch(lmax=150), 64) == 150


def test_a_compsep_band_is_described_by_its_tod_band_or_by_its_own_entry():
    """A `get_from: tod` band is found by its name alone, in whichever experiment holds it."""
    params = params_from_dict({**BASE, "compsep": {"bands": {
        "BandB": {"get_from": "tod", "polarization": "I"},
        "Map30": {**FILE_BAND, "eval_nside": 16}}},
        "experiments": {"EXP": {**BAND, "bands": {"BandA": {}}},
                        "EXP2": {**BAND, "bands": {"BandB": {}}}}})

    assert compsep_band_source(params, "BandB") is params.experiments.EXP2.bands.BandB
    assert compsep_band_source(params, "Map30") is params.compsep.bands.Map30


# ===================================================================
# Noise-PSD priors and fit range from the parameter file (NoisePSD.apply_param_file)
# ===================================================================

def _noise_band(**band_keys) -> Bunch:
    """The resolved block of band BandA, with the band keys `band_keys`."""
    params = params_from_dict({**BASE, "experiments": {"EXP": {**BAND, "bands": {
        "BandA": band_keys}}}})
    return params.experiments.EXP.bands.BandA


def test_noise_fit_range_applies_to_every_parameter_but_sigma0() -> None:
    model = NoisePSDOof()
    model.apply_param_file(_noise_band(psd_fit_nu_min=0.5, psd_fit_nu_max=2.0))
    np.testing.assert_array_equal(model.nu_fit[1:], [[0.5, 2.0], [0.5, 2.0]])
    assert np.isnan(model.nu_fit[0]).all()


def test_noise_prior_bounds_and_start_values_come_from_the_band():
    """The prior mean is also the start value, used when neither the parameter file nor the data
    files give initial noise parameters."""
    model = NoisePSDOof()
    model.apply_param_file(_noise_band(noise_prior_bounds={"fknee": [0.001, 5.0]},
                                       noise_prior={"fknee": [0.1, np.inf]}))
    np.testing.assert_allclose(model.P_uni[1], [0.001, 5.0])
    np.testing.assert_allclose(model.P_uni[2], BAND["noise_prior_bounds"]["alpha"])
    assert model.params[1] == pytest.approx(0.1)
    assert model.params[2] == pytest.approx(BAND["noise_prior"]["alpha"][0])


@pytest.mark.parametrize("keys", [{"noise_prior_bounds": {"fknee": [0.1]}},
                                  {"noise_prior": {"fknee": [0.1, 1.0, 2.0]}}])
def test_a_noise_prior_pair_must_have_two_numbers(keys):
    """`fknee: [0.1]` would become [0.1, 0.1], which holds fknee fixed at 0.1 without a word."""
    with pytest.raises(ValueError, match="must each be two numbers"):
        NoisePSDOof().apply_param_file(_noise_band(**keys))


def test_noise_prior_sets_the_informative_prior_from_the_parameter_file():
    """`noise_prior: {name: [mean, rms]}` must land in P_active, which the sampler reads."""
    model = NoisePSDOof()
    model.apply_param_file(_noise_band(noise_prior={"fknee": [5.0, 0.25], "alpha": [-2.0, 0.4]}))

    np.testing.assert_allclose(model.P_active[1], [5.0, 0.25])
    np.testing.assert_allclose(model.P_active[2], [-2.0, 0.4])
    # The prior is now actually consulted: at the mean it beats a value four rms away.
    assert model.log_prior(2, -2.0) > model.log_prior(2, -3.6)


def test_a_nonpositive_prior_rms_in_the_parameter_file_freezes_that_parameter():
    """The parameter-file route must reach C3's "hold this one fixed" switch, not just the prior."""
    model = NoisePSDOof()
    model.apply_param_file(_noise_band(noise_prior={"fknee": [10.0, -1.0]}))

    assert not model.is_sampled(1)
    assert model.is_sampled(2)


def test_a_model_takes_only_the_priors_of_its_own_parameters():
    """A white model has sigma0 alone, which is estimated from the data: the 1/f priors that
    every band states leave it as it was."""
    model = NoisePSDWhite()
    model.apply_param_file(_noise_band())
    assert np.isnan(model.P_uni).all() and np.isnan(model.params).all()
