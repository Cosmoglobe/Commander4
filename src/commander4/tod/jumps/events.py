"""Container for the jumps found in the TOD.

`JumpEvents` holds the jumps of one detector-scan: sudden offsets of the baseline.
`Jumps.events` holds one per detector-scan, in an (nscans, ndet) object array made by
`empty_jump_grid`. `Jumps`, the step that *finds* the jumps, is in `sampling.py` next to this file.
The number of jumps per detector-scan is always written to the chain file; the jumps themselves
only as optional debug output. They are not read back on restart, since detection finds them again
from the data.
"""
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# The arrays of a `JumpEvents`, which are also its dataset names in the debug chain output.
JUMP_EVENT_FIELDS = ("locations", "offsets", "cut_starts")


@dataclass(slots=True)
class JumpEvents:
    """The jumps of one detector-scan, with one entry per jump in every array.

    Attributes:
        locations: (njump,) First sample after each jump, from which its offset applies.
        offsets: (njump,) Offset in detector units that undoes each jump when added to the TOD.
        cut_starts: (njump,) First sample cut from the data before each jump: samples
            [cut_starts, locations) are bad data. Equal to `locations` (nothing cut) if not given.
    """

    locations: NDArray[np.int64]
    offsets: NDArray[np.float32]
    cut_starts: NDArray[np.int64] | None = None

    def __post_init__(self):
        """Normalize storage and check that all arrays have one entry per jump."""
        self.locations = np.asarray(self.locations, dtype=np.int64)
        self.offsets = np.asarray(self.offsets, dtype=np.float32)
        self.cut_starts = (self.locations.copy() if self.cut_starts is None
                           else np.asarray(self.cut_starts, dtype=np.int64))
        if (self.locations.ndim != 1 or self.locations.shape != self.offsets.shape
                or self.locations.shape != self.cut_starts.shape):
            raise ValueError("JumpEvents expects 1-D locations, offsets and cut_starts of the same "
                             "length.")

    @classmethod
    def empty(cls) -> "JumpEvents":
        """Return a container without jumps, for detector-scans with no jumps found."""
        return cls(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))

    @property
    def num_events(self) -> int:
        """Number of jumps in this detector-scan."""
        return int(self.locations.size)

    def offset_tod(self, ntod: int) -> NDArray[np.float32]:
        """Return the (ntod,) offsets that undo the jumps when added to the raw TOD.

        Each jump's offset applies from its location to the end of the scan, so later jumps add
        on top of earlier ones.
        """
        offsets_as_tod = np.zeros(ntod, dtype=np.float32)
        for location, offset in zip(self.locations, self.offsets):
            offsets_as_tod[location:] += offset
        return offsets_as_tod

    def good_sample_mask(self, ntod: int) -> NDArray[np.bool_]:
        """Return the (ntod,) mask that is False on the samples cut around the jumps."""
        mask = np.ones(ntod, dtype=bool)
        for cut_start, location in zip(self.cut_starts, self.locations):
            mask[cut_start:location] = False
        return mask


def empty_jump_grid(nscans: int, ndet: int) -> NDArray[np.object_]:
    """Return an (nscans, ndet) object array with its own empty `JumpEvents` in every cell.

    The cells are filled one by one: `np.full` would put one shared object in every cell, so
    changing the arrays of one cell in place would change all of them.
    """
    grid = np.empty((nscans, ndet), dtype=object)
    for iscan in range(nscans):
        for idet in range(ndet):
            grid[iscan, idet] = JumpEvents.empty()
    return grid
