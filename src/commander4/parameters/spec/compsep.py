"""Registry of the `compsep` block: what the component-separation side does with the band maps.

There is no CompSep nside: the resolution is per band (`eval_nside`) and per component (`lmax`).
Nothing here can be overridden per experiment or per band.
"""
from commander4.parameters.spec_types import P, REQUIRED

POLARIZATIONS = ("I", "QU", "IQU")
MAP_UNITS = ("uK_RJ", "mK_RJ", "K_RJ", "uK_CMB", "mK_CMB", "K_CMB", "MJy/sr")
PRECONDITIONERS = ("JointPreconditioner", "DiagonalJointPreconditioner", "BeamOnlyPreconditioner",
                   "MixingMatrixPreconditioner", "NoPreconditioner")

CG_SAMPLING_GROUP = dict(
    enabled=P(True, "Run this group."),
    comps=P("all", "The components whose amplitudes the group solves for: a list of names under "
            "`components`, or 'all'. The others are held fixed and subtracted from the band maps "
            "first.", type=(str, list)),
    bands=P("all", "The bands the group fits to: a list of names under `compsep.bands`, or "
            "'all'.", type=(str, list)),
    optimize=P(False, "false: draw a sample (a constrained realization). true: return the "
               "posterior maximum, whose power is biased low."),
    max_iter=P(200, "Largest number of CG iterations of the intensity solve."),
    max_iter_pol=P(200, "Largest number of CG iterations of the polarization solve."),
    err_tol=P(1.0e-8, "The CG stops when the squared preconditioned residual, relative to that of "
              "the right-hand side, is below this. 0 always runs max_iter iterations. Each solve "
              "starts from the current amplitudes, as in C3."),
    preconditioner=P("JointPreconditioner", "The preconditioner of the CG. The others leave parts "
                     "of JointPreconditioner out, for testing what each part contributes.",
                     choices=PRECONDITIONERS),
)

PER_PIXEL_SAMPLING_GROUP = dict(
    enabled=P(True, "Run this group."),
    comps=P("all", "The components the group solves for: a list of names under `components`, or "
            "'all'.", type=(str, list)),
    bands=P("all", "The bands the group fits to: a list of names under `compsep.bands`, or "
            "'all'.", type=(str, list)),
)

SAMPLED_PARAMETER = dict(
    proposal_sigma=P(REQUIRED, "Step length of the Gaussian proposal.", type=float),
    bounds=P(None, "Hard [lowest, highest] limits. A proposal outside them is rejected without a "
             "solve. Not set: no limits.", type=list),
    prior_mean=P(None, "Mean of a Gaussian prior. Not set, with prior_rms: a flat prior inside "
                 "the bounds.", type=float),
    prior_rms=P(None, "Standard deviation of that prior.", type=float),
)

MCMC_SAMPLING_GROUP = dict(
    enabled=P(True, "Run this group."),
    sample=dict(
        _doc="The components the group samples, by name, and for each the parameters it samples. "
             "Only the spectral index `beta` can be sampled yet. All parameters of the group are "
             "proposed together, and accepted or rejected together. The start value is the "
             "component's own `beta`; a beta that no group names stays fixed.",
        _any_name=dict(beta=SAMPLED_PARAMETER),
    ),
    update_amplitude_groups=P([], "Amplitude groups, by their names under "
                              "`compsep.cg_sampling_groups`, that are solved again inside each "
                              "accept/reject step. Empty: the amplitudes stay fixed."),
    numstep=P(1, "Metropolis-Hastings steps per Gibbs iteration."),
    chisq_bands=P("all", "The bands whose chi-squared decides accept or reject: a list of names "
                  "under `compsep.bands`, or 'all'.", type=(str, list)),
    chisq_mask=P(None, "A HEALPix mask (keep where > 0.5) that limits that chi-squared to a part "
                 "of the sky. It does not enter the amplitude solve.", type=str, path=True),
)

MAP_FILE = dict(
    path=P(None, "The FITS file.", type=str, path=True),
    dataset_names=P(None, "The FITS column names of I, Q and U. Always three entries; null for a "
                    "column that does not exist.", type=list),
)

COMPSEP_BAND = dict(
    _doc="One band that CompSep sees. `get_from: <experiment>` takes the map TOD processing made, "
         "and needs nothing more. `get_from: file` reads a map from disk, and must describe it: "
         "eval_nside, signal_map, rms_map, fwhm, freq and polarization.",
    enabled=P(True, "Use this band."),
    get_from=P(REQUIRED, "An experiment name, or 'file'.", type=str),
    polarization=P(None, "Which Stokes parameters CompSep uses. An IQU band takes two CompSep "
                   "ranks, an I or QU band one. Not set: the experiment band's `polarization`.",
                   choices=POLARIZATIONS),
    eval_nside=P(None, "File bands: the resolution CompSep works at. The map is regraded to it.",
                 type=int),
    lmax=P(None, "The highest multipole at which components are compared with this band. Not "
           "set: the experiment band's `lmax`; 3*eval_nside - 1 for a file band.", type=int),
    signal_map=MAP_FILE,
    rms_map=dict(
        type=P("rms", "rms: the file holds a standard deviation per pixel. debug_uniform: no "
               "file; the rms is the mean absolute signal everywhere.",
               choices=("rms", "debug_uniform")),
        **MAP_FILE,
    ),
    add_signal_fraction_to_rms=P(0.0, "Add this fraction of the mean absolute signal to the rms "
                                 "in quadrature."),
    fwhm=P(None, "File bands: the Gaussian beam of the map [arcmin].", type=float),
    freq=P(None, "File bands: the band centre [GHz]. SEDs are evaluated at this one frequency.",
           type=float),
    units=P(None, "File bands: the unit of the file. Not set: the unit in the FITS header.",
            choices=MAP_UNITS),
    ordering=P(None, "File bands: the HEALPix ordering. Not set: as the FITS header says.",
               choices=("RING", "NEST")),
)

COMPSEP = dict(
    _doc="What the component-separation side does with the band maps. Without any sampling group "
         "the run is TOD-only, against the fixed initial sky model.",
    enabled=P(True, "Run component separation. false: the run is TOD-only."),
    double_precision=P(False, "Work in double precision: the alms of the diffuse components and "
                       "the solvers. The band maps are always single precision. Doubles the "
                       "memory of the components."),
    common_res_fwhm=P(0.0, "Smooth every band (signal and rms) to this resolution [arcmin] before "
                      "solving. 0: off. Required by the per-pixel solver."),
    cg_sampling_groups=dict(
        _doc="Amplitude sampling with the global CG solver. Groups run in the order written.",
        _any_name=CG_SAMPLING_GROUP,
    ),
    per_pixel_sampling_groups=dict(
        _doc="Amplitude sampling pixel by pixel. Needs one nside and one beam for all bands "
             "(common_res_fwhm). Cannot be combined with CG groups.",
        _any_name=PER_PIXEL_SAMPLING_GROUP,
    ),
    mcmc_sampling_groups=dict(
        _doc="Metropolis-Hastings sampling of spectral indices. The order is that of C3: all "
             "amplitude groups, the MCMC groups, and then all amplitude groups again.",
        _any_name=MCMC_SAMPLING_GROUP,
    ),
    bands=dict(_any_name=COMPSEP_BAND),
)
