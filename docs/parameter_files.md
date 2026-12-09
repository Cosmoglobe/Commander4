# Working with parameter files

README §2.1 describes the file format. This page says where things are, and how to add a
parameter.

## Where things are

| What | Where |
|---|---|
| Every parameter: its default, explanation and allowed values | The registry, `src/commander4/parameters/spec/`: one module per top-level block |
| The same, as one file to read | `params/param_reference.yml`, written from the registry |
| What is the same in every run of an instrument: reader, flag bits, noise priors, bands, detectors | `params/instruments/<instrument>.yml` |
| What a run does | The run file, which includes an instrument file in its experiment block |

## Commands

```bash
c4-check-params run.yml        # The checks a run makes at start, and the number of MPI tasks.
c4-resolve-params run.yml      # Every value the run would use, with the defaults marked.
c4-explain-param gibbs.seed    # The default and explanation of one parameter.
c4-diff-params a.yml b.yml     # The differences between two runs (parameter or chain files).
commander4 -p run.yml --set gibbs.num_iterations=2   # Replace one value for this run.
```

## Adding a parameter

1. Add one entry to the registry block of the feature that reads it:
   `new_key=P(default, "What it is [unit]."),`. Add `type=` only when the default does not show
   the type, and `choices=` for a few legal values. Use `REQUIRED` when there is no default.
2. Read it in the code directly, e.g. `my_band.tod_processing.corr_noise.new_key`. Every key is
   present, so there is no default in the code and no `getattr` or `in` check.
3. Write the reference again: `c4-explain-param > params/param_reference.yml`. A test fails until
   you do.
4. A `REQUIRED` parameter, a renamed one or a removed one: change every parameter file in the
   repository. `tests/test_all_parameter_files.py` checks the run files in `params/`, and the
   full-run tests those in `tests/full_runs/`. An old key gets no
   message of its own: it fails at start as an unknown key, with the nearest known key suggested.

## Rules for a parameter

1. No registry entry, no parameter. The explanation gives the unit, if any, in brackets.
2. Required, a default, or `None`. `None` means "not used" or "the code computes it"; the
   explanation says which. A switch is off by default.
3. `null` in a file means the same as leaving the key out, and is legal only where the default is
   `None`. If "nothing" is a real choice, give it a word (`model: none`).
4. A parameter lives in the block of the feature that reads it, and no other feature reads it.
   Every TOD step has `enabled` (off by default, except sigma0) and `from_iter`. A named entry (a
   band, a component, a sampling group) has no `enabled`: it is left out with `!disable`.
5. No prefix that repeats the block name. Keys that share a prefix become a block:
   `Cl_prior: {amplitude, beta}`, not `Cl_prior_amplitude` and `Cl_prior_beta`.
6. One fact, one place. If two keys must agree, one of them should not exist.
7. One key with named values, not two switches: `monopole: keep | remove | only`.
8. A value that differs between instruments has no default: it goes in the instrument file. There
   it is set on the experiment or on every band, never both. An instrument file holds no
   `tod_processing`: what the TOD side does is the run's choice.
9. Names are lower case with underscores, and say what the value is, not how it is used.
10. A rule between parameters is checked in the code that reads the value. If it needs no data,
    also call it from `check_run` (`parameters/bands.py`), so that it fails at start and in
    `c4-check-params`.
