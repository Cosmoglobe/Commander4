"""Tests for the MCMC sampling-group chi-squared mask (C3's MCMC_SAMPLING_GROUP_CHISQ_MASK).

The mask restricts which pixels enter the accept/reject chi-squared of the sampler. It is not a
data mask: it never touches the noise model or the amplitude solve.
"""

import healpy as hp
import numpy as np
import pytest
from mpi4py import MPI
from pixell.bunch import Bunch

from commander4.compsep.spectral_sampling import _read_chisq_mask
from commander4.compsep.spectral_sampling import MCMCGroup, group_chisq
from commander4.data_models.band_map import BandMap
from commander4.parameters.resolve import params_from_dict
from commander4.sky.comp_list import CompList
from param_fakes import BASE, FILE_BAND

NSIDE = 2
NPIX = 12*NSIDE**2


def _zero_sky() -> CompList:
    """A single CMB component with zero alms, so the realized sky is identically zero."""
    cmb = {"component_class": "CMB", "lmax": 2, "polarization": "I"}
    comp_list = CompList.init_from_params(params_from_dict({
        **BASE, "components": {"CMB": cmb}, "compsep": {"double_precision": True}}))
    for comp in comp_list:
        comp.amps[:] = 0.0
    return comp_list


def _chisq(map_sky, inv_var, keep=slice(None), chisq_bands=("Band100",)) -> float:
    """The sampler's chi-squared of one band map against a zero sky, on one rank."""
    band_map = BandMap(np.asarray(map_sky, dtype=np.float64),
                       np.asarray(inv_var, dtype=np.float64),
                       nu=100.0, fwhm_arcmin=0.0, nside=NSIDE, lmax=2)
    mpi_info = Bunch(compsep=Bunch(comm=MPI.COMM_SELF, band_name="Band100", pol="I"))
    group = Bunch(chisq_bands=list(chisq_bands), chisq_pixels=keep)
    return group_chisq(mpi_info, group, band_map, _zero_sky())


class TestReadChisqMask:
    def test_thresholds_at_half(self, tmp_path):
        path = tmp_path / "chisq_mask.fits"
        hp.write_map(str(path), np.array([0.0, 0.4, 0.5, 0.6, 1.0] + [1.0]*(NPIX - 5)))
        keep = _read_chisq_mask(MPI.COMM_SELF, str(path), NSIDE)
        # C3's convention: strictly greater than 0.5 is kept, so 0.5 itself is masked out.
        np.testing.assert_array_equal(keep[:5], [False, False, False, True, True])

    def test_udgrades_to_the_band_nside(self, tmp_path):
        """A mask given at a different nside is brought to the band's resolution."""
        coarse = np.ones(12)          # nside 1
        coarse[0] = 0.0
        path = tmp_path / "coarse_mask.fits"
        hp.write_map(str(path), coarse)
        keep = _read_chisq_mask(MPI.COMM_SELF, str(path), NSIDE)
        assert keep.size == NPIX
        # The four nside-2 children of the masked nside-1 pixel are dropped, nothing else.
        assert keep.sum() == NPIX - 4

    def test_a_file_band_without_eval_nside_takes_the_resolution_of_its_file(self, tmp_path):
        """Without `eval_nside` the band map keeps the resolution of its file, and so does the
        mask."""
        hp.write_map(str(tmp_path / "map.fits"), np.zeros(NPIX))
        hp.write_map(str(tmp_path / "mask.fits"), np.ones(12))  # nside 1
        sync = {"component_class": "Synchrotron", "lmax": 2, "polarization": "I",
                "beta": -3.1, "nu_ref": 30.0}
        params = params_from_dict({**BASE, "components": {"sync": sync}, "compsep": {
            "bands": {"Map30": {**FILE_BAND, "signal_map": {
                "path": str(tmp_path / "map.fits"), "dataset_names": ["I_STOKES", None, None]}}},
            "mcmc_sampling_groups": {"beta": {"sample": {"sync": {"beta": {"proposal_sigma": 0.1}}},
                                              "chisq_mask": str(tmp_path / "mask.fits")}}}})
        mpi_info = Bunch(compsep=Bunch(comm=MPI.COMM_SELF, band_name="Map30"))

        group = MCMCGroup.init_from_params(params, "beta", [], mpi_info)

        assert group.chisq_pixels.size == NPIX


class TestMaskedChi2:
    def test_masked_chisq_equals_explicit_partial_sum(self):
        rng = np.random.default_rng(7)
        map_sky = rng.normal(0.0, 2.0, (1, NPIX))
        rms = rng.uniform(0.5, 2.0, (1, NPIX))
        keep = rng.random(NPIX) > 0.5

        expected = np.sum((map_sky[0, keep]/rms[0, keep])**2)
        assert _chisq(map_sky, 1.0/rms**2, keep=keep) == pytest.approx(expected)

    def test_zero_weight_pixels_contribute_zero_not_nan(self):
        """Unobserved pixels (map_inv_var = 0) must not poison the chi-squared."""
        map_sky = np.full((1, NPIX), 3.0)
        inv_var = np.ones((1, NPIX))
        inv_var[0, :6] = 0.0

        assert _chisq(map_sky, inv_var) == pytest.approx((NPIX - 6)*3.0**2)

    def test_a_band_outside_chisq_bands_contributes_nothing(self):
        map_sky = np.full((1, NPIX), 3.0)
        assert _chisq(map_sky, np.ones((1, NPIX)), chisq_bands=["OtherBand"]) == 0.0
