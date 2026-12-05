"""Thinning of the chain outputs, one interval each.

`output.chains.interval` is a block with one entry per output. Anything else -- a bare number, or a
key no writer reads -- is refused rather than reinterpreted, because either would silently thin the
wrong outputs or nothing at all.

`bands` and `compsep` each gate a whole file. `maps` gates only the `maps/` group inside the band
file, so the maps appear when both `bands` and `maps` fire; the writer applies that, this module
only covers the per-kind schedule.
"""
import pytest

from commander4.file_io.chain_writer import CHAIN_KINDS, should_write_chain
from commander4.parameters.resolve import params_from_dict
from param_fakes import BASE


def _params(interval=None):
    """The resolved parameters with `output.chains.interval` as given (None: not written)."""
    chains = {} if interval is None else {"interval": interval}
    return params_from_dict({**BASE, "output": {**BASE["output"], "chains": chains}})


def test_each_output_takes_its_own_interval():
    params = _params({"bands": 2, "compsep": 3, "maps": 6})
    written = {kind: [i for i in range(1, 8) if should_write_chain(params, kind, i)]
               for kind in CHAIN_KINDS}
    assert written["bands"] == [1, 3, 5, 7]
    assert written["compsep"] == [1, 4, 7]
    assert written["maps"] == [1, 7]


def test_a_missing_entry_means_every_iteration():
    """Only the output you name is thinned; the other two keep writing every iteration."""
    params = _params({"maps": 5})
    assert [i for i in range(1, 12) if should_write_chain(params, "maps", i)] == [1, 6, 11]
    assert all(should_write_chain(params, "bands", i) for i in range(1, 12))
    assert all(should_write_chain(params, "compsep", i) for i in range(1, 12))


def test_an_absent_interval_block_means_every_iteration():
    params = _params(None)
    for kind in CHAIN_KINDS:
        assert all(should_write_chain(params, kind, i) for i in range(1, 8))


def test_a_scalar_interval_is_refused():
    """A bare `interval: 2` says nothing about *which* output to thin, so it cannot be applied."""
    with pytest.raises(ValueError, match="interval .*must be a block of parameters"):
        _params(2)


def test_unknown_interval_keys_are_refused():
    """A key no writer reads would thin nothing at all, which must not pass silently."""
    with pytest.raises(ValueError, match="Unknown parameter 'output.chains.interval.tod"):
        _params({"tod": 1, "compsep": 1, "datamaps": 5})
