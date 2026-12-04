"""The parameter registry: every parameter of the parameter file, in one place.

One module per top-level block. To add a parameter, add one `P(...)` entry to the block that
reads it. See `parameters/spec_types.py` for the record types.

    RESOLVED   the parameter tree the code reads, after `parameters/resolve.py`
    WRITTEN    what may be written in a parameter file
    RENAMED    old keys, and what to write instead

The two trees differ in one place: in a file, any band key may be written on the experiment.
"""
from commander4.parameters.spec.run import GIBBS, RESOURCES, OUTPUT
from commander4.parameters.spec.compsep import COMPSEP
from commander4.parameters.spec.components import COMPONENTS
from commander4.parameters.spec.experiments import BAND, EXPERIMENT, EXPERIMENTS

RESOLVED = dict(
    gibbs=GIBBS,
    resources=RESOURCES,
    output=OUTPUT,
    compsep=COMPSEP,
    components=COMPONENTS,
    experiments=EXPERIMENTS,
)

# What a parameter file may contain: the same as RESOLVED, except that an experiment block may
# hold any band key besides `bands`. Such a key then holds for all bands of the experiment
# (`resolve.apply_levels` copies it down).
WRITTEN = dict(RESOLVED, experiments=dict(_any_name={**BAND, **EXPERIMENT}))

# Keys that were renamed, moved or removed. An entry matches the end of a key's path, with `*` for
# a name: "params.nu0" matches in every component. The message is shown when a parameter file
# still uses the old key. Delete an entry a year after the change.
RENAMED = {
    "general": "the 'general' block was split into gibbs, resources, output, compsep and the "
               "experiments' tod_processing",
    "tod_processing": "write it under experiments.<exp>.tod_processing, for all bands of that "
                      "experiment",
    "enabled": "removed: to leave something out, delete it or write `<key>: !disable`",
    "corr_noise.sample_sigma0": "write it as tod_processing.sigma0.enabled",
    "corr_noise.sigma0_method": "write it as tod_processing.sigma0.method",
    "corr_noise.sigma0_decimation": "write it as tod_processing.sigma0.decimation",
    "mapmaker": "write it in tod_processing",
    "abs_gain": "write it in tod_processing",
    "rel_gain": "write it in tod_processing",
    "temporal_gain": "write it in tod_processing",
    "tau_ms": "write it as transfer_function.tau_ms",
    "tau_sec": "write it as transfer_function.tau_sec",
    "gap_fill_method": "removed: gaps are always filled as in C3",
    "dense_matrix_debug_mode": "the dense-matrix mode was removed",
    "mcmc_sampling_groups.*.parameters": "removed: the `sample` block says what is sampled",
    "mcmc_sampling_groups.*.comps": "name the components as the keys of `sample`",
    "params.shortname": "removed: the component's name is its key under `components`",
    "params.longname": "removed: the component's name is its key under `components`",
    "params.spatially_varying_MM": "removed: it follows from the SED",
    "params.nu0": "renamed to 'nu_ref'",
    "params.nu_0": "renamed to 'nu_ref'",
    "params.smoothing_prior_FWHM": "use Cl_prior_FWHM",
    "params.smoothing_prior_amplitude": "use Cl_prior_amplitude",
    "params.sample_spectral_index":
        "name the component in the `sample` block of an MCMC sampling group",
    "params.spectral_index_proposal_sigma":
        "write it as compsep.mcmc_sampling_groups.<group>.sample.<component>.beta.proposal_sigma",
    "params.spectral_index_bounds":
        "write it as compsep.mcmc_sampling_groups.<group>.sample.<component>.beta.bounds",
    "params.spectral_index_prior":
        "write it as prior_mean and prior_rms in the MCMC group's sample.<component>.beta",
}
