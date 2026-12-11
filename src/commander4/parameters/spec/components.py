"""Registry of the `components` block: the sky model.

It is not part of `compsep`, because the TOD side builds its sky model from these components
also when component separation is off. Amplitudes are stored in uK_RJ at `nu_ref`. The key of
each component block is its name: the sampling groups refer to it, and the chain file stores the
component under `comps/<name>/`.

The other keys of a component block depend on its `component_class`. `COMPONENT_PARAMS` lists
them per class, so a new component class needs one new entry there.
"""
from commander4.parameters.spec_types import P, REQUIRED, Switch
from commander4.parameters.spec.compsep import MAP_UNITS, POLARIZATIONS

INIT_FROM_DOC = ("Start the amplitudes from a FITS map or a CompSep chain file, when the chain "
                 "the run starts from (gibbs.init_chain, or its own with chain_status: append) "
                 "does not hold this component. Not set: zero amplitudes.")

# The settings of every component whose amplitudes are spherical-harmonic coefficients.
DIFFUSE = dict(
    polarization=P(REQUIRED, "The Stokes parameters the component is defined in.",
                   choices=POLARIZATIONS),
    init_from=P(None, INIT_FROM_DOC, type=str, path=True),
    init_from_fwhm=P(0.0, "The beam the init_from map is already smoothed with [arcmin]. A band "
                     "then applies only the rest of its own beam, and a sharper band sees the map "
                     "at this beam. Only for a FITS map; a chain file records its own. 0: "
                     "unsmoothed.", type=float),
    lmax=P(REQUIRED, "Band limit of the amplitudes. Keep it at or below the highest band lmax, or "
           "the multipoles above are set by the prior alone.", type=int),
    Cl_prior=dict(
        _doc="The Gaussian prior on the amplitudes, as a power spectrum (C3's power_law_gauss): "
             "D_l = amplitude * (l/l_pivot)^beta * exp(-l(l+1) sigma^2), with sigma from FWHM. "
             "Each value but l_pivot is one number or an [I, QU] pair.",
        amplitude=P(None, "D_l at l_pivot, in `units` squared. Not set: no prior on this "
                    "component (C3's CL_TYPE = none).", type=float, per_pol=True),
        beta=P(0.0, "Slope of D_l.", type=float, per_pol=True),
        FWHM=P(0.0, "Gaussian roll-off of D_l [arcmin]. 0: none.", type=float, per_pol=True),
        l_pivot=P(50, "The multipole at which `amplitude` is given."),
        l_apod=P(None, "Above this multipole the prior is tapered to zero at lmax (C3's "
                 "COMP_L_APOD). Not set: lmax, i.e. no taper. When lmax is above the highest band "
                 "lmax, set it at or below that, so that the multipoles no band sees get no "
                 "full-strength draw.", type=int, per_pol=True),
        l_tighten=P(0, "Below this multipole the prior is tightened, which holds the large "
                    "scales to the prior mean (C3's COMP_AMP_PRIOR_LMAX). 0: none. Use it with "
                    "err_tol 0 in the CG group.", type=int, per_pol=True),
    ),
    units=P(None, "The unit of the init_from map, the prior mean map and Cl_prior.amplitude (C3's "
            "COMP_UNIT). Not set: uK_RJ.", choices=MAP_UNITS),
    amp_prior_mean_map=P(None, "A FITS map of the mean of the amplitude prior (C3's "
                         "COMP_AMP_PRIOR_MAP). Not set: zero mean.", type=str, path=True),
)

NU_REF = P(REQUIRED, "Reference frequency of the amplitudes [GHz].", type=float, per_pol=True)

COMPONENT_PARAMS = dict(
    CMB=dict(
        **DIFFUSE,
        nu_ref=P(1.0, "Reference frequency of the amplitudes [GHz]. At 1 GHz, uK_RJ and "
                 "uK_CMB are almost the same.", type=float, per_pol=True),
    ),
    ThermalDust=dict(
        **DIFFUSE,
        beta=P(REQUIRED, "Emissivity index of the modified blackbody. The start value when an MCMC "
               "group samples it.", type=float),
        T=P(REQUIRED, "Dust temperature [K].", type=float),
        nu_ref=NU_REF,
    ),
    Synchrotron=dict(
        **DIFFUSE,
        beta=P(REQUIRED, "Power-law index in brightness temperature. The start value when an MCMC "
               "group samples it.", type=float),
        nu_ref=NU_REF,
    ),
    FreeFree=dict(
        **DIFFUSE,
        T=P(REQUIRED, "Electron temperature [K].", type=float),
        nu_ref=NU_REF,
    ),
    SpinningDust=dict(
        **DIFFUSE,
        template_path=P(REQUIRED, "The tabulated spectrum: a text file with frequency and "
                        "emissivity columns.", type=str, path=True),
        nu_peak=P(REQUIRED, "The table is shifted so that its peak is here [GHz].", type=float),
        nu_ref=NU_REF,
    ),
    RadioSources=dict(
        polarization=P(REQUIRED, "The Stokes parameters the component is defined in. Point "
                       "sources are intensity only.", choices=("I",)),
        init_from=P(None, INIT_FROM_DOC, type=str, path=True),
        template_path=P(REQUIRED, "The source catalogue: position and flux per source.", type=str,
                        path=True),
        nu_ref=P(REQUIRED, "Reference frequency of the catalogue fluxes [GHz].", type=float),
    ),
)

COMPONENT_CLASS = P(REQUIRED, "The kind of component, which decides its SED and its other keys.",
                    choices=tuple(COMPONENT_PARAMS))

COMPONENTS = dict(
    _doc="The sky model: one block per component, under a short name of your choice.",
    _any_name=Switch(on="component_class", entry=COMPONENT_CLASS, cases=COMPONENT_PARAMS),
)
