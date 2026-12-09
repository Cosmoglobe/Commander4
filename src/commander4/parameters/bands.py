"""Which bands and polbands run, the start check of a run (`check_run`), and rules on band
settings (`names_or_all`, `band_lmax`, `compsep_band_source`).

The blocks of the parameter file are described in the registry (`parameters/spec/`).
"""

import logging
from dataclasses import dataclass

from pixell.bunch import Bunch

logger = logging.getLogger(__name__)

# How a `polarization` setting of a band or a component splits into the polarizations that C4
# handles separately. An IQU band gives two polbands (a band in one polarization), and each
# CompSep rank works on one polband.
SPLIT_POLS = {"I": ("I",), "QU": ("QU",), "IQU": ("I", "QU")}


@dataclass(frozen=True)
class TODBandConfig:
    """Info about one TOD band."""
    experiment_name: str    # Name of the experiment this band is on (e.g. "PlanckLFI").
    band_name: str          # Unique name of this band (e.g. "LFI_30GHz").
    weight: float | None    # How expensive TOD processing of this band is. Used for load balancing.


@dataclass(frozen=True)
class CompSepPolBandConfig:
    """Info about one CompSep polband (the I or the QU part of a band)."""
    band_name: str          # Unique name of this band (e.g. "LFI_30GHz"). Used to match with TOD.
    pol: str                # "I" or "QU".


def enabled_tod_bands(params: Bunch) -> tuple[TODBandConfig, ...]:
    """Returns the TOD bands of all experiments, as a tuple of `TODBandConfig`s.

    A band or experiment that is not wanted is left out of the parameter file, or written as
    `<name>: !disable`.
    """
    bands = []
    seen_names: dict[str, str] = {}
    for experiment_name in params.experiments:
        experiment = params.experiments[experiment_name]
        for band_name in experiment.bands:
            band = experiment.bands[band_name]
            if band_name in seen_names:
                first_experiment = seen_names[band_name]
                raise ValueError(
                    f"TOD band name {band_name!r} occurs in both {first_experiment!r} and "
                    f"{experiment_name!r}. Band names route MPI messages and must be globally "
                    "unique across experiments."
                )
            if len(band.detectors) == 0:
                raise ValueError(f"experiments.{experiment_name}.bands.{band_name} has no "
                                 "detectors.")
            weight = band.band_weight
            if weight != "auto" and not (isinstance(weight, (int, float)) and weight > 0):
                raise ValueError(f"experiments.{experiment_name}.bands.{band_name}.band_weight is "
                                 f"{weight!r}; expected a positive number or 'auto'.")
            seen_names[band_name] = experiment_name
            bands.append(TODBandConfig(
                experiment_name=experiment_name,
                band_name=band_name,
                weight=None if weight == "auto" else float(weight),
            ))
    if len({band.weight is None for band in bands}) > 1:
        raise ValueError("Some TOD bands set a number as band_weight, and others use "
                         "'auto'. Set a number on every band, or on none.")
    return tuple(bands)


def enabled_compsep_polbands(params: Bunch) -> tuple[CompSepPolBandConfig, ...]:
    """Returns a tuple of CompSep "polbands" (bands in either I or QU), all I polbands first."""
    if not compsep_enabled(params):
        return ()

    tod_bands = {name: band for _, experiment in params.experiments.items()
                 for name, band in experiment.bands.items()}
    polbands_by_pol: dict[str, list[CompSepPolBandConfig]] = {"I": [], "QU": []}
    for band_name in params.compsep.bands:
        band = params.compsep.bands[band_name]
        polarization = band.polarization
        if band.get_from == "tod":
            if band_name not in tod_bands:
                raise ValueError(f"'compsep.bands.{band_name}' takes its map from TOD processing, "
                                 f"but no experiment has a band {band_name!r}. The TOD bands are "
                                 f"{list(tod_bands)}.")
            tod_pol = tod_bands[band_name].polarization
            if polarization is None:
                polarization = tod_pol
            # A polarization the TOD band does not make would leave its CompSep rank waiting.
            if not set(SPLIT_POLS[polarization]) <= set(SPLIT_POLS[tod_pol]):
                raise ValueError(f"'compsep.bands.{band_name}' requests polarization "
                                 f"{polarization!r}, but TOD band {band_name!r} produces only "
                                 f"{tod_pol!r}.")
        for pol in SPLIT_POLS[polarization]:
            polbands_by_pol[pol].append(CompSepPolBandConfig(band_name=band_name, pol=pol))
    return tuple(polbands_by_pol["I"] + polbands_by_pol["QU"])


def check_run(params: Bunch) -> tuple[tuple[TODBandConfig, ...], tuple[CompSepPolBandConfig, ...]]:
    """Check the bands and the CompSep thread counts, as a run does at start, and return the TOD
    bands and the CompSep polbands.

    The sampling groups are checked separately (`compsep.processing.read_sampling_groups`), since
    reading them imports the CompSep code, which must wait until `init_mpi` has set the thread
    counts.
    """
    tod_bands = enabled_tod_bands(params)
    polbands = enabled_compsep_polbands(params)
    if len(tod_bands) + len(polbands) == 0:
        raise ValueError("The parameter file has no TOD bands or CompSep polbands.")
    # When CompSep runs, each TOD band exchanges maps with the CompSep band of the same name; MPI
    # pairs them by name alone, so a file band of that name would leave the job waiting forever.
    compsep_bands = params.compsep.bands
    for band in tod_bands if polbands else ():
        if band.band_name not in compsep_bands or compsep_bands[band.band_name].get_from != "tod":
            raise ValueError(f"'experiments.{band.experiment_name}.bands.{band.band_name}' is a "
                             f"TOD band, so CompSep needs 'compsep.bands.{band.band_name}' with "
                             "`get_from: tod`.")
    # One CompSep rank per polband, and a list gives each rank its own thread count. A TOD-only
    # run has no CompSep rank, and ignores the list.
    num_threads = params.resources.compsep.num_threads
    if polbands and isinstance(num_threads, list) and len(num_threads) != len(polbands):
        raise ValueError(f"'resources.compsep.num_threads' has {len(num_threads)} entries, but "
                         f"the run has {len(polbands)} CompSep ranks (one per polband: "
                         f"{[f'{p.band_name} {p.pol}' for p in polbands]}).")
    return tod_bands, polbands


def names_or_all(names: list[str] | str | None, known_names: list[str],
                 setting: str) -> list[str]:
    """The names a setting selects: `names` itself, or all of `known_names` for "all" or None."""
    if names is None or names == "all":
        return list(known_names)
    if isinstance(names, str):
        raise ValueError(f"'{setting}' must be a list of names or \"all\", not {names!r}.")
    unknown = sorted(set(names) - set(known_names))
    if unknown:
        raise ValueError(f"'{setting}' names unknown {unknown}. The known names are "
                         f"{known_names}.")
    return list(names)


def band_nside(band: Bunch) -> int:
    """The map resolution of one band: its `eval_nside`, or the FITS header's NSIDE when a file
    band leaves `eval_nside` unset.
    """
    if band.eval_nside is not None:
        return band.eval_nside
    # Imported here: astropy imports NumPy, which must not be loaded before `init_mpi` has set the
    # thread counts in the environment.
    from astropy.io import fits
    return int(fits.getheader(band.signal_map.path, 1)["NSIDE"])


def band_lmax(band: Bunch, nside: int) -> int:
    """The harmonic bandlimit of one band: its `lmax` parameter, or `3*nside - 1` if unset.

    This is C4's equivalent of C3's `BAND_LMAX`, which is likewise stated per band. It is the lmax
    of the band's `BandMap`, and thereby the highest multipole at which any component can be
    compared against this band's data: `Component.comp2band` truncates the component alms to it,
    both in the CG solver and in every realized band sky (`CompList.get_sky_at_nu`). `3*nside - 1`
    is the full bandlimit of a HEALPix map at this resolution, so the default lets a band constrain
    everything its own pixelization can carry.

    Args:
        band: The band's block: its experiment band, or its `compsep.bands` entry for a
            `get_from: file` band.
        nside: The band's map resolution, i.e. its `eval_nside`.
    """
    return 3*nside - 1 if band.lmax is None else band.lmax


def compsep_band_source(params: Bunch, band_name: str) -> Bunch:
    """The block that describes the map of a CompSep band, with its `eval_nside` and `lmax`.

    That is its `compsep.bands` entry for a `get_from: file` band, and the experiment band of the
    same name for a `get_from: tod` band. Band names are unique across experiments.
    """
    if params.compsep.bands[band_name].get_from == "file":
        return params.compsep.bands[band_name]
    for _, experiment in params.experiments.items():
        if band_name in experiment.bands:
            return experiment.bands[band_name]
    raise ValueError(f"'compsep.bands.{band_name}': no experiment has a band {band_name!r}.")


# The three method-specific sections a sampling group can live in. Compsep exists to run these, so
# without any group there is nothing for a compsep rank to do.
SAMPLING_GROUP_SECTIONS = ("cg_sampling_groups", "per_pixel_sampling_groups",
                           "mcmc_sampling_groups")


def compsep_enabled(params: Bunch) -> bool:
    """Whether component separation runs at all: whether there is any sampling group.

    False means TOD-only mode: no compsep ranks are allocated, and the TOD side runs against the
    fixed initial sky model it builds from `components`.
    """
    return any(len(params.compsep[section]) > 0 for section in SAMPLING_GROUP_SECTIONS)