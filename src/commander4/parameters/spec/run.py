"""Registry of the `gibbs`, `resources` and `output` blocks: the run itself.

None of these can be overridden per experiment or per band.
"""
from commander4.parameters.spec_types import P, REQUIRED

LOG_LEVELS = ("debug", "verbose", "info", "summary", "warning", "error", "critical", "off")

GIBBS = dict(
    _doc="The Gibbs chains. Commander4 always runs two chains, because the TOD side and the "
         "CompSep side each work on one of them at any time.",
    num_iterations=P(REQUIRED, "Total length of the chains. A run that appends to saved chains "
                     "samples only the iterations that are missing.", type=int),
    seed=P(1995, "Master random seed. The same seed, parameters and number of MPI ranks give the "
           "same chain, also when a run is continued."),
    chain_status=P("new", "new: start at iteration 1 and overwrite existing chain files. append: "
                   "continue the chains in output.dir after their newest complete iteration "
                   "(new chains, with a warning, if there is none).", choices=("new", "append")),
    init_chain=P(None, "Start new chains from the newest complete iteration of this run "
                 "directory; '<dir>:<iteration>' picks one. It wins over a component's own "
                 "init_from.", type=str, path=True),
)

RESOURCES = dict(
    _doc="Thread counts. The number of MPI tasks per band is derived from the bands.",
    tod=dict(
        num_threads=P(1, "Threads per TOD rank."),
    ),
    compsep=dict(
        num_threads=P(1, "Threads per CompSep rank: one number, or a list with one number "
                      "per rank. `c4-suggest-threads` suggests a list.", type=(int, list)),
    ),
)

OUTPUT = dict(
    _doc="Everything the run writes, to disk and to the console.",
    dir=P(REQUIRED, "Output directory. Created if missing.", type=str, path=True),
    logging=dict(
        _doc="Each level includes everything above it in this list: "
             + " < ".join(LOG_LEVELS[:-1]) + ". The log file is <dir>/logs/run-<run-id>.log.",
        console=dict(level=P("info", "Level of the console log.", choices=LOG_LEVELS)),
        file=dict(level=P("debug", "Level of the log file; off writes none.", choices=LOG_LEVELS)),
    ),
    profiling=P(False, "Run cProfile on every rank and write the results to logs/."),
    plots=dict(enabled=P(False, "Write diagnostic figures to plots/ during the run. Read only by "
                         "the constrained-CMB loop scripts in compsep/; a normal run writes no "
                         "figures, and c4-plot-chain plots its chains.")),
    chains=dict(
        write=P([1], "Which of the two chains are written: [1], [2] or [1, 2]."),
        interval=dict(
            _doc="Write every n-th iteration. `maps` thins only the maps/ group inside the band "
                 "file, which is by far the largest output; keep it a multiple of `bands`.",
            bands=P(1, "For the band chain files."),
            compsep=P(1, "For the CompSep chain files."),
            maps=P(1, "For the maps inside the band chain files."),
        ),
        maps_nside=P("native", "Resolution the maps are written at: 'native' (each band's "
                     "eval_nside) or an nside, to which finer maps are degraded.",
                     type=(int, str)),
        nside_chisq=P(256, "Resolution of the CompSep chi-squared map."),
        include=dict(
            _doc="Optional datasets. Each costs memory, disk or both.",
            orbital_dipole_maps=P(False, "maps/orbdipole: the binned orbital dipole."),
            corr_noise_maps=P(False, "maps/corrnoise: the binned correlated-noise draw."),
            sky_model_maps=P(False, "maps/skymodel: the sky model the iteration ran against."),
            residual_maps=P(False, "maps/res: binned TOD residual (data minus sky, dipole, n_corr "
                            "and sidelobes)."),
            sidelobe_maps=P(False, "maps/sidelobe: the binned far-sidelobe pickup. Needs "
                            "far_beam_deconvolution."),
            hit_maps=P(False, "maps/nhit: number of unflagged samples per pixel."),
            cov_maps=P(False, "maps/cov: the 6 unique elements of P^T N^-1 P per pixel."),
            chisq_map=P(False, "chi2/map in the CompSep chain, at nside_chisq."),
            compsep_residual_maps=P(False, "residuals/<band>_<pol> in the CompSep chain, at full "
                                    "resolution. Gathers every band map on one rank."),
            tod_power_spectra=P(True, "tod_ps_*: binned power spectra of the raw, residual and "
                                "n_corr TODs of every detector-scan (2 kB each)."),
            ncorr_tods=P(False, "DEBUG: every correlated-noise TOD, per sample. Very large."),
            residual_tods=P(False, "DEBUG: every residual TOD, per sample. Very large."),
            jump_events=P(False, "DEBUG: location and size of every jump."),
            glitch_events=P(False, "DEBUG: the glitch events and template shapes."),
        ),
    ),
)
