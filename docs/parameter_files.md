# Working with parameter files

This page describes the file format, says where things are, and how to add a parameter.

## Writing a parameter file

A parameter file is six top-level blocks, each named after the part of the program that reads them: `gibbs`, `resources`, `output`, `components`, `experiments` and `compsep`. What the TOD side does with a band is its `tod_processing` block. Any key of a band, `tod_processing` included, may be written on its experiment instead, and then holds for all bands of the experiment; a band's own value wins, key by key through nested blocks. Every parameter is listed in the registry under `src/commander4/parameters/spec/`, and a run stops at start on a key the registry does not know.

Parameter files can include other parameter files with a line `? !include 'path/to/file.yml'`. The include works as if the file were pasted at the line: its keys join the block the line stands in, at the place of the line. The `? ` makes the line valid YAML, so editors and YAML tools can read the file. The path is relative to the file that holds the line, unless it is absolute. `~` and environment variables such as `$HOME` are expanded, as in a shell. A key may be written again after an include: two blocks merge key by key, and the later value replaces the earlier one. So to replace an included value, write the key below the `? !include` line. A block that changes its type (`model`, `component_class` or `get_from`) replaces the earlier block as a whole. A key written twice in the same block of one file is an error, since it is usually a copied block whose name was not changed. A block whose lines are all commented out keeps the block it would replace. At start, a warning lists every value that a later one replaced, and the file of the later value. `--set` values come last. `<key>: !disable` deletes that key and everything below it, as if it had never been written; it also deletes a value that came from an included file above it. This is how to leave out an experiment, a band, a component, a sampling group or a CompSep band, which have no `enabled` key. Written after a key whose block is still below it, `!disable` keeps the block in the file but out of the run, and deleting the tag brings it back. A band may also `!disable` a key written on its experiment. Mapmaking always runs and sigma0 is estimated unless switched off; every other TOD step is off unless its `enabled` is true. YAML tags other than `!include` and `!disable` are an error.

What is the same in every run of an instrument is in its own file under `params/instruments/`: the reader, the flag bits, the noise priors and fit range, the bands and the detectors. A run file includes it in the experiment block, and adds or replaces what belongs to the run. A file included in an experiment may not set `tod_processing`: what the TOD side does is a choice of the run, so it is always written in a run file. A run file may include a shared base run file at its top, and replace some of its values. A band's own value wins over its experiment's, wherever each is written, also when the band's value comes from the instrument file. A value on an experiment that every band replaces therefore has no effect, and gives a warning at start. To avoid the trap, an instrument file sets a key either on the experiment or on every band, never both, and never on only some bands. This is a rule for the instrument files, not a check: a run file may change a value for some bands.

A CompSep band (`compsep.bands.<name>`) either takes the map TOD processing makes of the experiment band of the same name (`get_from: tod`), with that band's polarization unless `polarization` is set; or reads a map from disk (`get_from: file`), and then describes it: `polarization`, `freq`, `fwhm` and `signal_map`.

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
