"""Utils module for `PlanetBeams`
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from mpi4py import MPI
from numpy.typing import NDArray
from pixell.bunch import Bunch

from commander4.data_models.detector_group_tod import DetectorGroupTOD
from commander4.diagnostics.performance import benchmark, log_memory
from commander4.parameters.schema import read_settings, resolve_param
from commander4.tod.step import ChainArrays, TODStep
from commander4.tod.view import TODView
from astropy.time import Time, TimeDelta
from astropy.coordinates import SkyCoord, get_body_barycentric, Galactic,\
    CartesianRepresentation, HeliocentricTrueEcliptic
from commander4.tod.planet_beams.utils import RadialGrid, lookup_pids_planet_in_filelist

if TYPE_CHECKING:
    from commander4.tod.samples import TODSamples

logger = logging.getLogger(__name__)

class RadialGrid:
    def __init__(self, stepsize:float, Nbins:int, start:float = 0.0):
        self.bins = np.arange(start=start, stop=Nbins*stepsize, step=stepsize)

    def dist2idx(self, r):
        return np.digitize(r, self.bins)

    def idx2dist(self, i):
        return self.bins[i]

    @property
    def Nbins(self):
        return len(self.bins)

    @property
    def start(self):
        return min(self.bins)

    @property
    def end(self):
        return max(self.bins)

    @property
    def bin_size(self):
        if len(self.bins) > 1:
            return (max(self.bins) - min(self.bins))/(len(self.bins) - 1)
        else:
            return None


def lookup_pids_planet_in_filelist(pids:NDArray, planets:list[str], filepath:str):
    """ 
    Takes a list of scand ids (pids) and returns only those that are present in the filelist at `filepath`
    and which are there associated to one of the planets in `planets`.
    """
    pids_out, planets_out = [],[]
    with open(filelist_path) as infile:
        infile.readline()
        for line in infile:
            la = line.split()
            #assumes columns formatted as: pid, path, planet, [...whatever...]
            pid_file, planet_file = int(la[0]), la[2]
            if planet_file in planets:
                for pid in pids:
                    if pid == pid_file:
                        pids_out.append(pid)
                        planets_out.append(planet_file)
            else:
                continue
    return pids_out, planets_out

def xyz_helioc_au2icrs_cartesian(satpos_xyz_helioc_au):
    r_heliocentric = CartesianRepresentation(satpos_xyz_helioc_au, unit='au')
    obs_helio = SkyCoord(
        r_heliocentric,
        representation_type='cartesian',
        frame=HeliocentricTrueEcliptic(obstime=(times[0]))
    )
    return obs_helio.transform_to('icrs').cartesian

def pix2ridx(nside:float, pixs:NDArray, times:Time, body:str, satpos_xyz_helioc_au:NDArray, 
             radial_pixelization:RadialGrid) -> NDArray:
    """
    Transforms the pixel indexes of ONE scan represented with an `nside`, with corresponding
     MJD time given by `times_mjd`, into indexes of a radial pixelization object, given distances from
     an object `body` that can be found on SciPy's ephemeris, in arcmins.

    Args:
        nside: nside of pix indexes
        pixs: array containing the per-scan healpix pixel indexes, assumed in Galactic coordinates.
        times: series of per-sample Time (astropy).
        body: body to compute distance from.
        satpos_icrs: `CartesianRepresentation` of the satellite position in icrs reference system.
        radial_pixelization: grid chosen for the radial map.
    
    Returns:
        array of indexes in the radial map representation.
        array of angular separations in arcmins.
    """
    if len(pixs) != len(times):
        raise ValueError("pixs and times must have matching length.")
    satpos_icrs = xyz_helioc_au2icrs_cartesian(satpos_xyz_helioc_au)
    l_s, b_s = hp.pix2ang(nside, pixs, lonlat=True)
    pointing_s = SkyCoord(l=l_s, b=b_s, unit='deg', frame='galactic')
    target_icrs = get_body_barycentric(body, times, ephemeris='de440')
    r_relative = target_icrs - satpos_icrs
    target_from_obs = SkyCoord(r_relative, frame='icrs', representation_type = 'cartesian')
    target_galactic = target_from_obs.transform_to(Galactic())
    sep_arcmins_s = np.array(target_galactic.separation(pointing_s).deg*60.0)
    return radial_pixelization.dist2idx(sep_arcmins_s), sep_arcmins_s