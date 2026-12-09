"""`Jumps`: sudden baseline offsets in the detector-scans, and the step that finds them.

C4 samples this every Gibbs iteration (C3 leaves the equivalent commented out). The jumps are
stored per detector-scan in `Jumps.events` (see `events.py`), and `TODView.get_tod` removes them,
as steps of the demodulated TOD, so the data themselves are never modified.

The jumps are either read from the flag stream (``method: flags``), for data files that mark them,
or found in the TOD by a step filter (``method: search``, `_find_steps`), for data files that do
not.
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
from commander4.tod.jumps.events import JumpEvents, empty_jump_grid, JUMP_EVENT_FIELDS
from commander4.tod.step import ChainArrays, TODStep
from commander4.tod.view import TODView

if TYPE_CHECKING:
    from commander4.tod.samples import TODSamples

logger = logging.getLogger(__name__)


class Jumps(TODStep):
    """The jumps of one band's detector-scans on one rank.

    With ``method: flags`` the jumps are read from the flag stream again on every pass. With
    ``method: search`` the positions found are kept from pass to pass, and the search stops after
    ``search_until_iter``, so that the later iterations all sample the same model. Neither is read
    back on restart: the first pass after a restart searches again, whatever the iteration.

    Sampled:
        events: (nscans, ndet) object array holding the `JumpEvents` of each detector-scan.

    Attributes:
        cfg: The `tod_processing.jump_detection` settings: whether and from which iteration jumps
            are detected, the number of samples on each side of a jump its offset is measured
            from (`window`), and how the jumps are found (`method` and the `search_*` settings);
            plus, for ``method: flags``, the experiment's `jump_bitmask`, the flag bits that mark
            a jump.
        positions: (nscans, ndet) object array, for ``method: search`` only. Each element holds an
            int64 array with the jump positions of one detector-scan: the first sample after each
            step found so far. Every element starts as an empty array (no jumps), and is replaced by
            a longer array when the search finds jumps there.
        searched: Whether this run has searched for jumps yet (``method: search`` only).
        write_events: Whether the chain file gets the jumps themselves, as optional debug output
            (`output.chains.include.jump_events`). The number of jumps per detector-scan is always
            written while detection is on (c4-plot-chain shows it).
    """

    def __init__(self, experiment_data: DetectorGroupTOD, params: Bunch, my_band: Bunch,
                 band_comm: MPI.Comm, chain: int):
        self.cfg = read_settings(params, "jump_detection", ("tod_processing",),
                                 {"enabled": False, "from_iter": 1, "window": 10,
                                  "method": "flags", "search_until_iter": None,
                                  "search_window": 20, "search_threshold": 5.0, "search_cut": 1})
        if not self.cfg.enabled:
            return
        if self.cfg.method == "flags":
            # The jumps are where the flags in the TOD files have a bit of `jump_bitmask` set.
            # Here we read that bitmask from the parameter file, `experiments.<experiment_name>`.
            self.cfg.jump_bitmask = resolve_param(
                params, "jump_bitmask", (f"experiments.{experiment_data.experiment_name}",),
                default=None)
            if self.cfg.jump_bitmask is None or self.cfg.jump_bitmask < 1:
                raise ValueError("Jump detection from flags is enabled, but the experiment has no "
                                 "jump_bitmask.")
        elif self.cfg.method == "search":
            # Otherwise, prepare the positions array
            # Filled element by element, because NumPy cannot put an array into every element of
            # an object array in one call: it tries to spread the array's values over the
            # elements instead.
            self.positions = np.empty((experiment_data.nscans, experiment_data.ndet), dtype=object)
            for index in np.ndindex(self.positions.shape):
                self.positions[index] = np.empty(0, dtype=np.int64)
            self.searched = False
        else:
            raise ValueError("jump_detection.method must be 'flags' or 'search', not "
                             f"{self.cfg.method!r}.")

        self.events = empty_jump_grid(experiment_data.nscans, experiment_data.ndet)
        self.write_events = bool(getattr(params.output.chains.include, "jump_events", False))


    def chain_arrays(self) -> ChainArrays:
        """This rank's jump output for the band's chain file.

        Always gives `jump_counts`, the number of jumps per detector-scan. With
        `output.chains.include.jump_events` it also gives the locations, offsets and cut starts of
        every jump, written as ``jumps/<scan ID>/<detector name>/<field>``. This is output only:
        neither is read back on a restart, so a restarted run finds and measures the jumps again.
        """
        if not self.cfg.enabled:
            return ChainArrays()
        nscans, ndet = self.events.shape
        # The number of jumps per detector-scan.
        jump_counts = np.zeros((nscans, ndet), dtype=np.int64)
        # The locations, offsets and cut_starts of the jumps, per detector-scan that has any.
        jumps_per_detector_scan = {}
        for iscan in range(nscans):
            for idet in range(ndet):
                events = self.events[iscan, idet]
                jump_counts[iscan, idet] = events.num_events
                if self.write_events and events.num_events > 0:
                    jumps_per_detector_scan[(iscan, idet)] = {
                        field: getattr(events, field) for field in JUMP_EVENT_FIELDS}
        arrays = ChainArrays(per_scan={"jump_counts": jump_counts})
        if self.write_events:
            arrays.per_detector_scan["jumps"] = jumps_per_detector_scan
        return arrays


    @benchmark("jump-detect")
    def sample(self, tod_samples: TODSamples, compsep_output: NDArray, iteration: int) -> None:
        """Find the jumps of every detector-scan and store the offsets that remove them.

        Where the jumps are depends on `method`:
            flags: the contiguous regions with a non-zero
                ``flag & experiments.[experiment_name].jump_bitmask``.
            search: the steps that `_find_steps` finds in the residual. The jumps found
                earlier are removed first, so only new ones show. The search runs in every
                iteration up to ``search_until_iter`` (in all iterations if it is null), and
                always in the first pass of a run, also after a restart. A jump found keeps its
                position for the rest of the run, and ``search_cut`` samples on each side of it
                are masked.
        For each jump, the offset is estimated from the last ``window`` valid samples before it
        and the first ``window`` valid samples after it (see `_measure_offsets`). Validity is
        defined by the "jump" processing mask (made in `TODView._fullres_mask`). The means are
        taken of the residual in both windows. The residual is obtained with
        ``get_tod(keep=("jumps",))``, which has every model subtracted off except the jumps.
        This means that a change of the sky across the jump does not bias the offset. The offset
        is the mean before the jump minus the mean after it, and is added to all later samples
        whenever a TOD is requested through ``TODView``.
        """
        band_comm, experiment_data = tod_samples.band_comm, tod_samples.experiment_data
        search = self.cfg.method == "search" and (
            self.cfg.search_until_iter is None or iteration <= self.cfg.search_until_iter
            or not self.searched)
        scan_view = TODView(experiment_data, tod_samples, compsep_output=compsep_output)
        num_applied_local = 0  # Jumps on this rank with a measured offset that is applied.
        num_skipped_local = 0  # Jumps on this rank with too few valid samples to measure.
        num_found_local = 0    # New jumps the search found on this rank in this iteration.
        offsets_local = []
        jump_counts_local = []

        for view in scan_view.iter_focused():
            jumps, num_skipped = JumpEvents.empty(), 0
            if self.cfg.method == "flags":
                # The sky model is only built on detector-scans where flagged jumps are provided.
                # This saves time if most detector-scans are not flagged as jumps
                if np.any(view.flag & self.cfg.jump_bitmask):
                    # The offset is measured with the sky removed, so a change of the sky across
                    # the jump is not counted as part of it. The sky map may hold a little of the
                    # jump itself (because the sky is made from the data too), but that error is
                    # much smaller.
                    jumps, num_skipped = _detect_jumps(view.get_tod(keep=("jumps",)), view.flag,
                                                       view.get_mask(proc_mask_type="jump"),
                                                       self.cfg.window, self.cfg.jump_bitmask)
            else:
                temp_positions = self.positions[view.iscan, view.idet]
                if search or temp_positions.size > 0:
                    # Load the data minus every model (glitches, sky, dipole, far sidelobes),
                    # preserving any jumps that exist too. The correlated noise is not a model
                    # here, so it stays in.
                    residual = view.get_tod(keep=("jumps",))
                    # Get the keep region that we are allowed to fit for jumps, as a bool tod
                    valid = view.get_mask(proc_mask_type="jump")
                if search:
                    # Load the jumps found so far to use as a tod correction
                    known_offsets_tod = self.events[view.iscan, view.idet].offset_tod(residual.size)
                    # Add it to the data minus sky model, search for steps in what's left
                    found = _find_steps(residual + known_offsets_tod, valid, self.cfg.search_window,
                                        self.cfg.search_threshold)
                    # A step next to a known jump is what is left of that jump, not a new one.
                    if temp_positions.size > 0 and found.size > 0:
                        distance = np.abs(found[:, None] - temp_positions[None, :]).min(axis=1)
                        found = found[distance > self.cfg.search_window]
                    temp_positions = np.sort(np.concatenate((temp_positions, found)))
                    self.positions[view.iscan, view.idet] = temp_positions
                    num_found_local += found.size
                if temp_positions.size > 0:
                    # Samples [cut_starts, locations) are cut, and the offset applies from
                    # `locations` on.
                    cut_starts = np.maximum(temp_positions - self.cfg.search_cut, 0)
                    locations = np.minimum(temp_positions + self.cfg.search_cut,
                                           view.detector.ntod)
                    measured, offsets = _measure_offsets(residual, cut_starts, locations, valid,
                                                         self.cfg.window)
                    # A jump without enough valid samples on a side keeps its cut, but no offset.
                    jumps = JumpEvents(locations, offsets, cut_starts)
                    num_skipped = int(np.sum(~measured))
            self.events[view.iscan, view.idet] = jumps
            jump_counts_local.append(jumps.num_events)
            num_skipped_local += num_skipped
            # A searched jump that could not be measured is kept for its cut, with offset 0.
            applied = jumps.offsets != 0
            offsets_local.extend(jumps.offsets[applied].astype(np.float64, copy=False))
            num_applied_local += int(np.sum(applied))

        if search:
            self.searched = True
        num_applied = band_comm.reduce(num_applied_local, op=MPI.SUM, root=0)
        num_skipped = band_comm.reduce(num_skipped_local, op=MPI.SUM, root=0)
        num_found = band_comm.reduce(num_found_local, op=MPI.SUM, root=0)
        gathered_offsets = band_comm.gather(np.asarray(offsets_local, dtype=np.float64), root=0)
        gathered_jump_counts = band_comm.gather(np.asarray(jump_counts_local, dtype=np.int32),
                                                root=0)

        if band_comm.Get_rank() == 0:
            if search:
                frozen = (self.cfg.search_until_iter is not None
                          and iteration >= self.cfg.search_until_iter)
                logger.info(f"Chain {tod_samples.chain} iter{iteration} "
                            f"{experiment_data.band_name} jump search: found {num_found} new "
                            "jumps." + (" The jump positions are fixed from now on." if frozen
                                        else ""))
            all_jump_counts = np.concatenate(gathered_jump_counts)
            if all_jump_counts.size > 0:
                logger.debug(
                    f"Band {experiment_data.band_name} jump counts per detector-scan: "
                    f"min={np.min(all_jump_counts)}, avg={np.mean(all_jump_counts):.2f}, "
                    f"max={np.max(all_jump_counts)} over {all_jump_counts.size} samples."
                )
            if num_applied > 0:
                all_offsets = np.concatenate([arr for arr in gathered_offsets if arr.size > 0])
                logger.info(f"Chain {tod_samples.chain} iter{iteration} "
                            f"{experiment_data.band_name} jump detection: applied {num_applied} "
                            f"offsets, skipped {num_skipped}, median |offset| = "
                            f"{np.median(np.abs(all_offsets)):.3e}.")
            elif num_skipped > 0:
                logger.info(f"Chain {tod_samples.chain} iter{iteration} "
                            f"{experiment_data.band_name} jump detection skipped {num_skipped} "
                            "flagged regions because there were not enough valid samples around "
                            "them.")

        log_memory("jump-detect")


def _detect_jumps(tod: NDArray[np.floating], flag: NDArray[np.integer],
                  valid_mask: NDArray[np.bool_], n_window: int,
                  jump_bitmask: int) -> tuple[JumpEvents, int]:
    """Estimate jump offsets from flagged regions and neighboring valid samples.

    Args:
        tod: TOD in detector units to measure the offsets on, normally the residual.
        flag: Per-sample flag stream. Each run of consecutive samples with a non-zero
            ``flag & jump_bitmask`` is one region, which marks where one jump happened. A region
            can be longer than one sample.
        valid_mask: Boolean mask defining which samples are allowed in the pre/post windows.
        n_window: Number of valid samples to average on each side of a jump.
        jump_bitmask: Integer bitmask used to tag jumps in the flag stream.

    Returns:
        The jumps found, plus the number of flagged jump regions that were skipped because either
        side lacked enough valid samples.
    """
    jump_indices = np.flatnonzero((flag & jump_bitmask) != 0)
    if jump_indices.size == 0:
        # No jump events, zero jumps found
        return JumpEvents.empty(), 0

    # A break is the position in jump_indices of the last flagged sample of a jump region.
    # The last jump region has none, since no gap follows it.
    breaks = np.flatnonzero(np.diff(jump_indices) > 1)
    # Each region is [start, stop): its first flagged sample, and the first sample after it.
    # For example, flagged samples 1000-1019 and 1500-1504 give starts [1000, 1500] and
    # stops [1020, 1505].
    # The starts are the first flagged sample, and the first flagged sample after each break.
    jump_starts = np.concatenate(([jump_indices[0]], jump_indices[breaks + 1]))
    # The stops are the sample after each break, and the sample after the last flagged sample.
    jump_stops = np.concatenate((jump_indices[breaks] + 1, [jump_indices[-1] + 1]))
    # This is hard to follow but works if you do an example on pen and paper

    measured, offsets = _measure_offsets(tod, jump_starts, jump_stops, valid_mask, n_window)
    return JumpEvents(jump_stops[measured], offsets[measured]), int(np.sum(~measured))


def _measure_offsets(tod: NDArray[np.floating], starts: NDArray[np.int64],
                     stops: NDArray[np.int64], valid_mask: NDArray[np.bool_],
                     n_window: int) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Measure the offset across each jump region [starts, stops) from the valid samples around it.

    The offset is the mean of the last `n_window` valid samples before the region minus the mean of
    the first `n_window` valid samples after it, so adding it to the samples from `stops` on
    undoes the jump. The regions are taken in order, each measured on the TOD with the earlier
    jumps already undone.

    Args:
        tod: TOD in detector units to measure the offsets on, normally the residual.
        starts, stops: (njump,) The jump regions, in increasing order.
        valid_mask: Boolean mask defining which samples are allowed in the pre/post windows.
        n_window: Number of valid samples to average on each side of a jump.

    Returns:
        (njump,) bool, False for a jump with fewer than `n_window` valid samples on a side, and
        (njump,) the offsets, 0 for those jumps.
    """
    valid_indices = np.flatnonzero(valid_mask)
    corrected_tod = np.array(tod, copy=True)
    measured = np.zeros(len(starts), dtype=bool)
    offsets = np.zeros(len(starts))
    for i, (start, stop) in enumerate(zip(starts, stops)):
        before_stop = np.searchsorted(valid_indices, start, side="left")
        after_start = np.searchsorted(valid_indices, stop, side="left")
        before_indices = valid_indices[max(0, before_stop - n_window):before_stop]
        after_indices = valid_indices[after_start:after_start + n_window]
        if before_indices.size < n_window or after_indices.size < n_window:
            continue
        offsets[i] = (np.mean(corrected_tod[before_indices], dtype=np.float64)
                      - np.mean(corrected_tod[after_indices], dtype=np.float64))
        measured[i] = True
        corrected_tod[stop:] += offsets[i]
    return measured, offsets


def _find_steps(tod: NDArray[np.floating], valid_mask: NDArray[np.bool_], n_window: int,
                threshold: float) -> NDArray[np.int64]:
    """Find the steps in a TOD: places where its level changes suddenly.

    A step filter gives, between every two neighbouring valid samples, the mean of the `n_window`
    valid samples after minus the mean of the `n_window` valid samples before. A step is
    reported where the output's absolute value is above `threshold` times its robust spread, the
    standard deviation that its median absolute deviation implies. The spread is set by the noise,
    slow 1/f drift included, not by the few steps. Only valid samples are used, so a step inside a
    flagged stretch is found at the first valid sample after it.

    With 1/f noise, a short window leaves much white noise and a long one takes in drift. For
    SPIDER-like noise (fknee 0.3 Hz, alpha -2.2, 24 Hz sampling), 20 samples is about right.

    Args:
        tod: TOD in detector units to search, normally the residual.
        valid_mask: Boolean mask of the samples to use.
        n_window: Number of valid samples averaged on each side.
        threshold: Detection threshold, in units of the robust spread of the filter output.

    Returns:
        (nstep,) The first sample after each step, in increasing order. Steps closer together than
        `n_window` valid samples are found as one.
    """
    valid_indices = np.flatnonzero(valid_mask)
    nvalid = valid_indices.size

    # If the window is too large/valid indices too small, don't report any steps
    if nvalid < 2*n_window + 1:
        return np.empty(0, dtype=np.int64)

    # We are going to step filter every sample at once using a cumsum instead of a loop
    # We are going to use the fact that the sum of valid samples [a, b) is csum[b] - csum[a].
    csum = np.concatenate(([0.0], np.cumsum(tod[valid_indices], dtype=np.float64)))

    # A step between valid samples k-1 and k: mean of [k, k+n) minus mean of [k-n, k).
    # Cannot start with k less than n_window. The last search is when k + n_window = nvalid
    k = np.arange(n_window, nvalid - n_window + 1)

    # Sum up the window after k and subtract the window before k, and divide by n_window
    step = ((csum[k + n_window] - csum[k]) - (csum[k] - csum[k - n_window]))/n_window
    # Now step contains the value of the step filter at each location k
    # We want to convert the step value into significance of deviation, and threshold on
    # that. First, we want an idea of what that baseline spread in the step filter output
    # is. We assume Gaussian noise and use median absolute deviation (MAD) instead of std
    # to be more robust to outliers. 1.4826 converts MAD to Gaussian STD
    spread = 1.4826*np.median(np.abs(step - np.median(step)))
    if spread == 0:
        return np.empty(0, dtype=np.int64)
    # Identify the values outside the sigma threshold
    above = np.flatnonzero(np.abs(step) > threshold*spread)
    if above.size == 0:
        return np.empty(0, dtype=np.int64)
    # A step in the data lifts the output over 2*n_window samples around it.
    # The convolution of a step with a step filter is a triangle. So we need to identify
    # each run of outputs above the threshold, with gaps of at most n_window, as one step.
    # Then, the peak of each run is the location of the step
    runs = np.split(above, np.flatnonzero(np.diff(above) > n_window) + 1)
    peaks = np.array([run[np.argmax(np.abs(step[run]))] for run in runs])

    return valid_indices[k[peaks]]
