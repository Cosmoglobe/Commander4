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
from param_fakes import BAND, BASE
from commander4.tod.noise.psd import NoisePSDOof, NoisePSDWhite
from commander4.parameters.schema import (band_lmax, compsep_enabled, enabled_compsep_polbands,
                                          enabled_tod_bands)


def _params(compsep_bands=(), tod_bands=(("BandA", 4), ("BandB", 2)), groups=True) -> Bunch:
    """The resolved parameters of one experiment, plus the compsep bands asked for.

    `groups` adds one CG sampling group, since compsep ranks are only allocated when there is
    something to sample. Pass `groups=False` for a run without any.
    """
    compsep = {"bands": {name: {"get_from": "EXP", "polarization": pol}
                         for name, pol in compsep_bands}}
    if groups:
        compsep["cg_sampling_groups"] = {"amps": {}}
    return params_from_dict({**BASE, "compsep": compsep, "experiments": {"EXP": {
        **BAND, "bands": {name: {"band_weight": weight} for name, weight in tod_bands}}}})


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
        "    BandA: {get_from: EXP, polarization: IQU}\n"
        "    BandB: !disable\n")
    written, _ = load_params(str(tmp_path / "params.yml"))
    written["experiments"]["EXP"].update(BAND)
    params = params_from_dict({**BASE, **written})

    assert [band.band_name for band in enabled_tod_bands(params)] == ["BandA"]
    assert len(enabled_compsep_polbands(params)) == 2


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


# ===================================================================
# Noise-PSD priors and fit range from the parameter file (NoisePSD.apply_param_file)
# ===================================================================

def _noise_band(**band_keys) -> Bunch:
    """The resolved block of band BandA, with the band keys `band_keys`."""
    params = params_from_dict({**BASE, "experiments": {"EXP": {**BAND, "bands": {
        "BandA": band_keys}}}})
    return params.experiments.EXP.bands.BandA


@pytest.mark.parametrize("limits, expected", [
    ({}, [[0.1, 3.0], [0.2, 4.0]]),
    ({"psd_fit_nu_min": 0.0}, [[0.0, 3.0], [0.0, 4.0]]),
    ({"psd_fit_nu_max": 2.0}, [[0.1, 2.0], [0.2, 2.0]]),
    ({"psd_fit_nu_min": 0.5, "psd_fit_nu_max": 2.0}, [[0.5, 2.0], [0.5, 2.0]]),
])
def test_noise_fit_limits_are_applied_to_model(limits: dict, expected: list[list[float]]) -> None:
    """YAML limits override only the specified endpoints."""
    band = _noise_band(tod_processing={"corr_noise": {"enabled": True, **limits}})
    model = NoisePSDOof(nu_fit=[[np.nan, np.nan], [0.1, 3.0], [0.2, 4.0]])
    model.apply_param_file(band)
    np.testing.assert_array_equal(model.nu_fit[1:], expected)
    assert np.isnan(model.nu_fit[0]).all()


def test_noise_prior_bounds_left_alone_when_the_parameter_file_is_silent():
    """A reader's instrument-appropriate defaults must survive an unconfigured parameter file."""
    model = NoisePSDOof(P_uni=[[np.nan, np.nan], [0.03, 40.0], [-4.0, -2.0]],
                        nu_fit=[[np.nan, np.nan], [0, 3.0], [0, 3.0]])
    model.apply_param_file(_noise_band())
    np.testing.assert_allclose(model.P_uni[1], [0.03, 40.0])
    np.testing.assert_allclose(model.P_uni[2], [-4.0, -2.0])
    np.testing.assert_array_equal(model.nu_fit[1:], [[0, 3.0], [0, 3.0]])


def test_noise_prior_bounds_override_only_the_named_parameters():
    model = NoisePSDOof(P_uni=[[np.nan, np.nan], [0.03, 40.0], [-4.0, -2.0]])
    model.apply_param_file(_noise_band(noise_prior_bounds={"fknee": [0.001, 5.0]}))
    np.testing.assert_allclose(model.P_uni[1], [0.001, 5.0])
    np.testing.assert_allclose(model.P_uni[2], [-4.0, -2.0])  # untouched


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


def test_a_noise_prior_for_a_parameter_the_model_lacks_is_rejected():
    """A white model has no fknee, so its prior would be ignored without a word."""
    with pytest.raises(ValueError, match="fknee"):
        NoisePSDWhite().apply_param_file(_noise_band(noise_prior={"fknee": [1.0, 1.0]}))
