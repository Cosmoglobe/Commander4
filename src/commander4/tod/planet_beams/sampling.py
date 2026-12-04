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
from commander4.tod.planet_beams.utils import RadialGrid, BinnedBeamMapmakerI,\
    lookup_pids_planet_in_filelist, pix2ridx

import matplotlib.pyplot as plt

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
        npixels: number of bins to use for the beam representation.
        start: starting point for the beam gridding.
    """

    def __init__(self, 
                 experiment_data: DetectorGroupTOD, 
                 params: Bunch, my_band: Bunch,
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
        self.cfg.target_planets = list(resolve_param(params, "planets",
                (f"experiments.{experiment_data.experiment_name}.bands.{experiment_data.band_name}.planet_beams",),
                default=None))
        self.cfg.scanlist_path = resolve_param(params, "scanlist_path",
                (f"experiments.{experiment_data.experiment_name}.bands.{experiment_data.band_name}.planet_beams",),
                default=None)
        self.cfg.rmap = Bunch()
        self.cfg.rmap.stepsize = resolve_param(params, "stepsize",
                (f"experiments.{experiment_data.experiment_name}.bands.{experiment_data.band_name}.planet_beams",),
                default=None)
        self.cfg.rmap.npixels = resolve_param(params, "npixels",
                (f"experiments.{experiment_data.experiment_name}.bands.{experiment_data.band_name}.planet_beams",),
                default=None)
        self.cfg.rmap.start = resolve_param(params, "start",
                (f"experiments.{experiment_data.experiment_name}.bands.{experiment_data.band_name}.planet_beams",),
                default=0.0)

        self.rmap = RadialGrid(
            stepsize = self.cfg.rmap.stepsize, 
            npixels = self.cfg.rmap.npixels,
            start = self.cfg.rmap.start
            )
        
        self.band_comm = band_comm
        #scan selected for planet estimation, and corresponding planet for each of them.
        self.selected_pids, self.planets = lookup_pids_planet_in_filelist(
                                    experiment_data.scan_ids, 
                                    self.cfg.target_planets, 
                                    self.cfg.scanlist_path)
        #per-detector beam mapmakers
        self.mapmakers = dict(zip(experiment_data.det_names, 
                            [BinnedBeamMapmakerI(band_comm, self.rmap) for n in experiment_data.det_names]))
        #per-detector dict of per-scan dicts of gains. Initially ones.
        self.gains_s = dict(zip(experiment_data.det_names, 
                [dict(zip(self.selected_pids, np.ones(len(self.selected_pids), dtype=np.float32))) for n in experiment_data.det_names]))
        logger.warning(self.gains_s)
        #per-detector dict of per-scan dicts of pixs (relative to rmap) and indexes of original tod 
        # corresponding to selected scans and slices of them. Initially empty.
        self.det_scan_pixs = dict(zip(experiment_data.det_names, [{} for n in experiment_data.det_names]))
        self.det_scan_todidxs = dict(zip(experiment_data.det_names, [{} for n in experiment_data.det_names]))

        # #per-detector beam maps
        # self.beam_maps = dict(zip(experiment_data.det_names, np.zeros(len(experiment_data.det_names), 
        #                                                               dtype=np.float32)))
        # self.cfg.out_path = resolve_param(params, "out_path",
        #                                 (f"experiments.{experiment_data.experiment_name}",),
        #                                 default=None)

    @property
    def det_names(self):
        return list(self.mapmakers.keys())
    
    def beam_map(self, det_name:str):
        map = self.mapmakers[det_name].solved_map
        if map is None:
            ValueError("Tried to access final map before it was solved.")
        else:
            return map

    def normalize_gains(self) -> None:
        """
        Normalizes all the per-detector-scan gains relative to their average, to break the degeneracy
        between them and the beam map amplitude.
        """
        for det in self.det_names:
            d = self.gains_s[det]
            avg = sum(d.values()) / len(d)
            self.gains_s[det] = {k: v / avg for k, v in d.items()}

    def precompute_pix_idx(self, tod_samples: TODSamples, compsep_output: NDArray) -> None:
        """
        Extracts necessary information, computes radial distances and extracts the sliced tod and pix
        from view.
        """
        planet = self.cfg.target_planets[0] #FIXME: then remove and cycle over planets.
        scan_view = TODView(tod_samples.experiment_data, tod_samples, compsep_output=compsep_output)
        nside = tod_samples.experiment_data.nside
        for view in scan_view.iter_focused():
            if view.scan_id in self.selected_pids:
                flag = view.flag
                is_planet = (flag & self.cfg.planets_bitmask).astype(bool) 
                start_time, stop_time = view.scan_start_time, view.scan_stop_time
                times = np.linspace(start_time, stop_time, len(flag))
                times = Time(times, format='mjd') - TimeDelta(4383, format='jd') #temporary fix for scan time bug.
                #slice everything based on experiment's planet flags, to have less pix to convert to idx
                times = times[is_planet]
                pix = view.pix[is_planet]
                #get other auxiliary data from view
                det_name = view.det_name
                satpos_hc = view.detector.satpos_xyz_helioc_au
                ######
                # Then maybe move this out to compute it only once
                rpix, rdists_arcmin = pix2ridx(
                                nside=nside,
                                pixs=pix,
                                times=times,
                                body=planet,
                                satpos_xyz_helioc_au=satpos_hc,
                                radial_pixelization=self.rmap
                            )
                #######
                pix, times = None, None
                #slice again on distance threshold, based on the radial grid chosen
                max_dist_arcmin = self.rmap.end
                rpix = rpix[rdists_arcmin <= max_dist_arcmin]
                self.det_scan_todidxs[det_name][view.scan_id] = np.flatnonzero(is_planet)[rdists_arcmin <= max_dist_arcmin]
                self.det_scan_pixs[det_name][view.scan_id] = rpix
            else:
                continue

    def estimate_map(self,
                tod_samples: TODSamples, 
                compsep_output: NDArray, 
                iteration: int,
               ) -> None:
        """
        Forward Gibbs step, estimating m as: m_hat = (P^T g^T N^{-1} g P)^{-1} P^T g^T N^{-1} d
        
        In practice an inverse variance bin mapmaker.
        """
        planet = self.cfg.target_planets[0] #FIXME: then remove and cycle over planets.
        scan_view = TODView(tod_samples.experiment_data, tod_samples, compsep_output=compsep_output)
        for view in scan_view.iter_focused():
            if view.scan_id in self.selected_pids:
                det_name = view.det_name
                gain = self.gains_s[det_name][view.scan_id] #per-planet_scan relative gain, estimated in the backwards step.
                pix = self.det_scan_pixs[det_name][view.scan_id]
                todidx = self.det_scan_todidxs[det_name][view.scan_id]
                tod = view.get_tod()[todidx]
                inv_var = 1/view.sigma0**2
                self.mapmakers[det_name].accumulate(inv_var, pix, tod, gain)
        for det_name in self.det_names:
            map = self.mapmakers[det_name].finalize_all()
        ismaster = self.band_comm.Get_rank() == 0
        if ismaster:
            logger.warning(f"Finished map for {planet}")
            path = f"/mn/stornext/u3/leoab/HFI/beam_map_C4_{planet}_iter{iteration}.pdf"
            plt.figure(figsize=(10,6))
            plt.title(f"Beam map - {planet}")
            for det_name in self.det_names:
                    # logger.warning(f"rmap: {self.rmap.bins}")
                    # logger.warning(f"map: {map}")
                plt.plot(self.rmap.bins, map, label=f'detector {det_name}')
            plt.legend()
            plt.savefig(path)

    def estimate_gains(self,
            tod_samples: TODSamples, 
            compsep_output: NDArray, 
            iteration: int) -> None:
        """
        Forward Gibbs step, estimating g, per scan, as: g_s = (m^T cdot P^T_s d_s) / (m^T cdot P^T_s P_s m)

        Updates `self.gains_s` in-place.
        """
        planet = self.cfg.target_planets[0] #FIXME: then remove and cycle over planets.
        scan_view = TODView(tod_samples.experiment_data, tod_samples, compsep_output=compsep_output)
        for view in scan_view.iter_focused():
            if view.scan_id in self.selected_pids:
                det_name = view.det_name
                pix = self.det_scan_pixs[det_name][view.scan_id]
                todidx = self.det_scan_todidxs[det_name][view.scan_id]
                tod = view.get_tod()[todidx]
                m_s = self.beam_map(det_name)[pix] #The "gain" in the backwards step is given by the beam model.
                inv_var = 1/view.sigma0**2

                g_est = np.sum(inv_var*m_s*tod) / np.sum(inv_var*m_s*m_s)
                self.gains_s[det_name][view.scan_id] = g_est
        ismaster = self.band_comm.Get_rank() == 0
        if ismaster:
            path = f"/mn/stornext/u3/leoab/HFI/gains_C4_{planet}_iter{iteration}.pdf"
            plt.figure(figsize=(10,6))
            plt.title(f"Beam map - {planet}")
            for det_name in self.det_names:
                g_dict = self.gains_s[det_name]
                plt.plot(g_dict.values(), 'o', label=f'detector {det_name}')
            plt.legend()
            plt.savefig(path)

    def sample(self, 
               tod_samples: TODSamples, 
               compsep_output: NDArray, 
               iteration: int, 
               max_dist_arcmin:float=60.0
               ) -> None:
        """
        FIXME: For the moment acts on a single hardcoded planet.
        """
        max_iter = 10
        self.precompute_pix_idx(tod_samples, compsep_output) #Do this only once FIXME: find a way to do it when initializing the Plane Beam sampler
        for i in range(max_iter):
            self.estimate_map(tod_samples, compsep_output, i)
            self.estimate_gains(tod_samples, compsep_output, i)
            self.normalize_gains()
        #Forward step, estimate map:










        