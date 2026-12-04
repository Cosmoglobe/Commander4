"""Utils module for `PlanetBeams`
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from mpi4py import MPI
from numpy.typing import NDArray
from pixell.bunch import Bunch
import healpy as hp

from commander4.data_models.detector_group_tod import DetectorGroupTOD
from commander4.diagnostics.performance import benchmark, log_memory
from commander4.parameters.schema import read_settings, resolve_param
from commander4.tod.step import ChainArrays, TODStep
from commander4.tod.view import TODView
from astropy.time import Time, TimeDelta
from astropy.coordinates import SkyCoord, get_body_barycentric, Galactic,\
    CartesianRepresentation, HeliocentricTrueEcliptic

if TYPE_CHECKING:
    from commander4.tod.samples import TODSamples

logger = logging.getLogger(__name__)

class RadialGrid:
    def __init__(self, stepsize:float, npixels:int, start:float = 0.0):
        self.bins = np.arange(start=start+stepsize, stop=(npixels+1)*stepsize, step=stepsize)

    def dist2idx(self, r):
        return np.digitize(r, self.bins)

    def idx2dist(self, i):
        return self.bins[i]

    @property
    def npixels(self):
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
    with open(filepath) as infile:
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

def xyz_helioc_au2icrs_cartesian(satpos_xyz_helioc_au:NDArray, time:Time):
    r_heliocentric = CartesianRepresentation(satpos_xyz_helioc_au, unit='au')
    obs_helio = SkyCoord(
        r_heliocentric,
        representation_type='cartesian',
        frame=HeliocentricTrueEcliptic(obstime=time)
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
    satpos_icrs = xyz_helioc_au2icrs_cartesian(satpos_xyz_helioc_au, times[0])
    l_s, b_s = hp.pix2ang(nside, pixs, lonlat=True)
    pointing_s = SkyCoord(l=l_s, b=b_s, unit='deg', frame='galactic')
    target_icrs = get_body_barycentric(body, times, ephemeris='de440')
    r_relative = target_icrs - satpos_icrs
    target_from_obs = SkyCoord(r_relative, frame='icrs', representation_type = 'cartesian')
    target_galactic = target_from_obs.transform_to(Galactic())
    sep_arcmins_s = np.array(target_galactic.separation(pointing_s).deg*60.0)
    return radial_pixelization.dist2idx(sep_arcmins_s), sep_arcmins_s


class BinnedBeamMapmakerI:
    def __init__(self, comm:MPI.Comm, pixelization:RadialGrid):
        self.comm = comm
        self.pixelization = pixelization
        self.rhs_map = np.zeros(self.pixelization.npixels, dtype=np.float32)
        self.weight_map = np.zeros(self.pixelization.npixels, dtype=np.float32) #usually InvN
        self.solved_map = None

    def accumulate(self, weight: float, pix: NDArray, tod: NDArray, gain:float|NDArray):
        """Accumulates one scan to both ``LHS`` weight map and ``RHS`` map simultaneously.
        """
        pix = np.asarray(pix, dtype=np.int64)
        np.add.at(self.weight_map, pix, weight*gain*gain)
        np.add.at(self.rhs_map, pix, weight*tod*gain)

    def reduce_map(self, local_data: NDArray, root: int = 0) -> NDArray | None:
        """Sum the per-rank local buffers into a full-sky map on ``root`` (else return ``None``).

        Accepts a 1-D ``(n_local,)`` buffer (scalar maps) or a 2-D ``(npol, n_local)`` buffer; the
        returned full-sky map matches the input rank (``(npix,)`` or ``(npol, npix)``).
        """
        rank = self.comm.Get_rank()
        out = np.zeros_like(local_data) if rank == root else None
        self.comm.Reduce(local_data, out, op=MPI.SUM, root=root)
        return out

    def allreduce_map(self, local_data: NDArray) -> NDArray:
        """Sum the per-rank local buffers map in-place on all ranks.

        Accepts a 1-D ``(n_local,)`` buffer (scalar maps) or a 2-D ``(npol, n_local)`` buffer; the
        returned full-sky map matches the input rank (``(npix,)`` or ``(npol, npix)``).
        """
        rank = self.comm.Get_rank()
        self.comm.Allreduce(MPI.IN_PLACE, local_data, op=MPI.SUM)
        return local_data

    def finalize(self):
        """Sum the buffers of all ranks onto the master and solve each pixel there (collective).

        The local buffers are not reset to zero, to be reused in the next iteration.
        """
        is_master = self.comm.Get_rank() == 0
        self.weight_map = self.reduce_map(self.weight_map)
        self.rhs_map = self.reduce_map(self.rhs_map)

        if is_master:
            #Solve
            # logger.warning(f"Solved weight: {self.weight_map}")
            # logger.warning(f"Solved rhs: {self.rhs_map}")
            self.solved_map = np.where(self.weight_map != 0.0, self.rhs_map/self.weight_map, 0.0)
            # logger.warning(f"Solved map: {self.solved_map}")
        #reset rhs and weights for next iteration's mapmaking.
        self.rhs_map = np.zeros(self.pixelization.npixels, dtype=np.float32)
        self.weight_map = np.zeros(self.pixelization.npixels, dtype=np.float32)
        return self.solved_map

    def finalize_all(self):
        """Sum the buffers of all ranks on every rank and solve each pixel there (collective).

        The local buffers are then reset, ready for accumulation in the next iteration.
        """
        is_master = self.comm.Get_rank() == 0
        self.weight_map = self.allreduce_map(self.weight_map)
        self.rhs_map = self.allreduce_map(self.rhs_map)
        #Solve
            # logger.warning(f"Solved weight: {self.weight_map}")
            # logger.warning(f"Solved rhs: {self.rhs_map}")
        self.solved_map = np.where(self.weight_map != 0.0, self.rhs_map/self.weight_map, 0.0)
            # logger.warning(f"Solved map: {self.solved_map}")
        self.rhs_map = np.zeros(self.pixelization.npixels, dtype=np.float32)
        self.weight_map = np.zeros(self.pixelization.npixels, dtype=np.float32)
        return self.solved_map


# Stuff useful for future CG mapmaker to deconvolve TF:
def P(rmap:NDArray, pix:NDArray, tod_out:NDArray) -> NDArray:
    """
    SINGLE-SCAN Pointing operator that projects in-place the radial map `rmap` to the `tod_out`, for ONE SCAN.

    Args:
        rmap: radial map array in the `radial_pixelization` representation.
        r_pix: arrays containing the radial distances from the center of the planet "pixel" indexes, 
            relative to the "pixelization" (i.e. radial binning) chosen, for one scan.
        tod_out: array containing the radial template projected in time-domain, overwritten and returned.
    """
    tod_out[:] = rmap[r_pix]
    return tod_out

def P_T(tod: NDArray, r_pix:NDArray, rmap_out:NDArray, overwrite:bool=False) -> NDArray:
    """
    SINGLE-SCAN Transpose pointing operator that accumulates in-place the TOD `tods` to the radial map `rmap_out`.

    Args:
        tod: array containing the radial template projected in time-domain. 
        r_pix: array containing the radial distances from the center of the planet "pixel" indexes, 
            relative to the "pixelization" (i.e. radial binning) chosen, for one scan.
        rmap_out: radial map array in the `radial_pixelization` representation, overwritten and returned.

    Optional:
        overwrite: False by default. If False the provided `rmap_out` array is wiped to zeros before accumulating.
    """
    if not overwrite:
        rmap_out = np.zeros_like(rmap_out)
    rmap_out += np.bincount(r_pix, weights=tod, minlength=len(rmap_out))
    return rmap_out