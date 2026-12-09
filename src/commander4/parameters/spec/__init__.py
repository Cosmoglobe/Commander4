"""The parameter registry: every parameter of the parameter file, in one place.

One module per top-level block. To add a parameter, add one `P(...)` entry to the block that
reads it (rules: `docs/parameter_files.md`). See `parameters/spec_types.py` for the record types.

    RESOLVED   the parameter tree the code reads, after `parameters/resolve.py`
    WRITTEN    what may be written in a parameter file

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
