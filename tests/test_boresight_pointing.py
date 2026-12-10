"""Pointing built from a horizontal boresight path (the SO SAT files) comes out galactic."""
from types import SimpleNamespace

import h5py
import healpy as hp
import numpy as np
import pytest
from pixell import coordsys

from commander4.data_models.pointing import ScanBoresightPointing
from commander4.file_io.experiments.base_reader import TODReader

SITE = np.array([-67.78769, -22.96096, 5188.0])  # The SO site: lon [deg], lat [deg], alt [m].


def test_boresight_pointing_is_galactic() -> None:
    """The detector angles match horizontal -> equatorial (pixell) -> galactic (healpy)."""
    ntod, t_start, t_end = 200, 60537.18645709, 60537.22845333  # MJD, as in a SAT scan file
    bore = np.array([np.linspace(1.9, 2.6, ntod), np.full(ntod, 1.046), np.zeros(ntod)])
    pointing = ScanBoresightPointing(t_start, t_end, ntod, SITE, bore, np.zeros((1, 2)),
                                     np.zeros(1), nside=512)
    lat, lon, _ = pointing.get_det_point(0)

    ctime = (np.linspace(t_start, t_end, ntod) - 40587.0)*86400.0
    site = SimpleNamespace(lon=SITE[0], lat=SITE[1], alt=SITE[2], weather="toco")
    equ = coordsys.transform("hor", "equ", coordsys.Coords(az=bore[0], el=bore[1], roll=bore[2]),
                             ctime=ctime, site=site, weather="typical")
    theta_gal, phi_gal = hp.Rotator(coord=["C", "G"])(np.pi/2 - equ.dec, equ.ra)
    distance = hp.rotator.angdist([np.pi/2 - lat, lon], [theta_gal, phi_gal])
    assert np.degrees(distance).max()*60 < 1.0  # arcmin; equatorial would be tens of degrees off


def test_detector_offsets_are_read_as_eta_xi() -> None:
    """A row of `detoffs` is (eta, xi), as the SO SAT files store it; pixell takes (xi, eta)."""
    ntod, eta, xi, polang = 50, 0.01, -0.03, 0.2
    bore = np.array([np.linspace(1.9, 2.6, ntod), np.full(ntod, 1.046), np.zeros(ntod)])
    pointing = ScanBoresightPointing(60537.18, 60537.22, ntod, SITE, bore, np.array([[eta, xi]]),
                                     np.array([polang]), nside=512)
    lat, lon, psi = pointing.get_det_point(0)

    expected = pointing.bore_point * coordsys.rotation_xieta(np.array([xi]), np.array([eta]),
                                                             np.array([polang]))[:, None]
    np.testing.assert_allclose(lat, expected.lat[0])
    np.testing.assert_allclose(lon, expected.lon[0])
    np.testing.assert_allclose(psi, expected.psi[0])


def test_reader_refuses_a_boresight_that_is_not_horizontal(tmp_path) -> None:
    """A boresight file must state common/sys = 'hor'."""
    path = tmp_path / "scan.h5"
    with h5py.File(path, "w") as f:
        f["common/fsamp"] = 4.2
        f["common/sys"] = np.bytes_(b"equ")
        f["000001/common/ntod"] = 100
        f["000001/common/hufftree"] = np.array([1], dtype=np.int64)
        f["000001/common/huffsymb"] = np.array([0], dtype=np.uint8)
    reader = SimpleNamespace(det_names=["det0"], pol_eff=None, boresight_pointing=True)
    with h5py.File(path, "r") as f, pytest.raises(ValueError, match="horizontal"):
        TODReader.read_scan_header(reader, f, 1)
