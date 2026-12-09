"""The diagnostic plots draw a component at a band frequency as its amplitude map times its SED."""

import healpy as hp
import numpy as np

from commander4.diagnostics import plotting
from commander4.parameters.resolve import params_from_dict
from commander4.sky.comp_list import CompList
from param_fakes import BASE


def test_plotter_draws_a_diffuse_component_at_a_band_frequency() -> None:
    """At a band frequency the plotted map is the amplitude map times the SED."""
    params = params_from_dict({**BASE, "components": {"CMB": {
        "component_class": "CMB", "polarization": "IQU", "lmax": 11}}})
    cmb_I = list(CompList.init_from_params(params))[0]
    rng = np.random.default_rng(1)
    nalm = hp.Alm.getsize(cmb_I.lmax)
    cmb_I.amps = (rng.normal(size=(1, nalm)) + 1j*rng.normal(size=(1, nalm))).astype(np.complex64)

    at_100GHz = plotting._get_component_map(cmb_I, 100.0, 4, npol=1, ipol=0,
                                            smoothing_scale_radians=0.0)
    amplitude = plotting._get_component_map(cmb_I, np.nan, 4, npol=1, ipol=0,
                                            smoothing_scale_radians=0.0)
    np.testing.assert_allclose(at_100GHz, amplitude*cmb_I.get_sed(100.0), rtol=1e-6)
    assert cmb_I.get_sed(100.0) != 1.0
