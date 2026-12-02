"""`PlanetBeams`: module for estimating the main beam from planet data.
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
from commander4.tod.planet_beams.utils import RadialGrid, lookup_pids_planet_in_filelist, pix2ridx

if TYPE_CHECKING:
    from commander4.tod.samples import TODSamples

logger = logging.getLogger(__name__)


class PlanetBeams(TODStep):
    """The glitch events of one band's detector-scans on one rank, and the template shapes.

    Detection runs once per run, like C3's `first_call`, and `detected` records that. The events
    are not read back from a chain, so a restart detects them again, as C3 does.

    Sampled:
        radial beam map per detector.

    Attributes:
        cfg: The `tod_processing.planet_beams` settings: whether and from which iteration beams are
            estimated from planets.
        planets: list of string of what planets to use for beam estimation, e.g.: ['jupiter', 'saturn'].
        scanlist_path: path to the scanlist indicating which planet is present in each scan.
        stepsize: radial step size to use for the beam representation.
        nbins: number of bins to use for the beam representation.
        start: starting point for the beam gridding.
    """

    def __init__(self, experiment_data: DetectorGroupTOD, params: Bunch, my_band: Bunch,
                 band_comm: MPI.Comm, chain: int):
        self.cfg = read_settings(params, "planet_beams", ("tod_processing",),
                                 {"enabled": False, "from_iter": 1})
        if not self.cfg.enabled:
            return

        #Planet bitmask is set per experiment:
        self.cfg.planets_bitmask = resolve_param(params, "planets_bitmask",
                (f"experiments.{experiment_data.experiment_name}",),
                default=None)

        #Which planet to use, scanlist and pixelization is defined per-band.
        self.cfg.planets = resolve_param(params, "planets",
                (f"experiments.{experiment_data.experiment_name}.bands.{experiment_data.band_name}.planet_beams",),
                default=None)
        self.cfg.scanlist_path = resolve_param(params, "scanlist_path",
                (f"experiments.{experiment_data.experiment_name}.bands.{experiment_data.band_name}.planet_beams",),
                default=None)
        self.cfg.rmap = Bunch()
        self.cfg.rmap.stepsize = resolve_param(params, "stepsize",
                (f"experiments.{experiment_data.experiment_name}.bands.{experiment_data.band_name}.planet_beams",),
                default=None)
        self.cfg.rmap.nbins = resolve_param(params, "nbins",
                (f"experiments.{experiment_data.experiment_name}.bands.{experiment_data.band_name}.planet_beams",),
                default=None)
        self.cfg.rmap.start = resolve_param(params, "start",
                (f"experiments.{experiment_data.experiment_name}.bands.{experiment_data.band_name}.planet_beams",),
                default=None)

        self.rmap = RadialGrid(
            stepsize = self.cfg.rmap.stepsize, 
            Nbins = self.cfg.rmap.nbins,
            start = self.cfg.rmap.start
            )
        
        # self.cfg.out_path = resolve_param(params, "out_path",
        #                                 (f"experiments.{experiment_data.experiment_name}",),
        #                                 default=None)
        

    def sample(self, tod_samples: TODSamples, compsep_output: NDArray, iteration: int) -> None:
        """
        FIXME: For the moment acts on a single planet.
        """
        pids, planets = lookup_pids_planet_in_filelist(tod_samples.scan_ids, ['jupiter'], self.cfg.scanlist_path)
        scan_view = TODView(experiment_data, tod_samples, compsep_output=compsep_output)
        for view in scan_view.iter_focused():
            if view.scan_id in pids:
                flag = view.flag
                is_planet = (flag & self.cfg.planets_bitmask).astype(bool) 
                start_time, stop_time = view.scan_start_time, view.scan_stop_time
                times = np.linspace(start_time, stop_time, len(flag))
                times = Time(times, format='mjd') - TimeDelta(4383, format='jd') #temporary fix for scan time bug.
                #slice everything based on experiment's planet flags, to have less data to process.
                times = times[is_planet]
                tod = view.get_tod()[is_planet]
                pix = view.pix[is_planet]
                satpos_hc = view.detector.satpos_xyz_helioc_au
                ridxs = pix2ridx(
                    #TODO: fill this one!!! 
                )




        