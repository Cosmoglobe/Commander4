"""Tests for pure, reusable Commander4 parameter loading."""

import sys
from pathlib import Path

import pytest
import yaml

from commander4.parameters.parse import load_params, strip_disabled
from commander4.parameters.resolve import params_from_dict, resolve_params
from param_fakes import BAND, BASE

sys.path.insert(0, str(Path(__file__).parent.parent / "sims"))


def test_load_params_resolves_includes_relative_to_their_own_main_file(tmp_path) -> None:
    """Sequential loads must resolve identical include names relative to their own main file."""
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()

    (first_dir / "included.yml").write_text("name: first\n", encoding="utf-8")
    (second_dir / "included.yml").write_text("name: second\n", encoding="utf-8")
    (first_dir / "params.yml").write_text(
        "included:\n  ? !include included.yml\n", encoding="utf-8",
    )
    (second_dir / "params.yml").write_text(
        "included:\n  ? !include included.yml\n", encoding="utf-8",
    )

    first = load_params(str(first_dir / "params.yml"))
    second = load_params(str(second_dir / "params.yml"))

    assert first["included"]["name"] == "first"
    assert second["included"]["name"] == "second"


def test_include_adds_its_keys_at_its_place_in_the_block(tmp_path) -> None:
    """The keys of an included file join the surrounding block where the include stands."""
    (tmp_path / "wmap.yml").write_text("WMAPKa:\n  freq: 33.0\n", encoding="utf-8")
    (tmp_path / "lfi.yml").write_text("# LFI\nLFI30:\n  freq: 28.4\n\n", encoding="utf-8")
    (tmp_path / "params.yml").write_text(
        "bands:\n"
        "  Haslam:\n"
        "    freq: 0.408\n"
        "  ? !include wmap.yml\n"
        "  Planck857GHz:\n"
        "    freq: 857.0\n"
        "  ? !include 'lfi.yml'  # quoted, with a trailing comment\n",
        encoding="utf-8",
    )

    params_dict = load_params(str(tmp_path / "params.yml"))

    assert params_dict == {"bands": {"Haslam": {"freq": 0.408}, "WMAPKa": {"freq": 33.0},
                                     "Planck857GHz": {"freq": 857.0}, "LFI30": {"freq": 28.4}}}
    assert list(params_dict["bands"]) == ["Haslam", "WMAPKa", "Planck857GHz", "LFI30"]


@pytest.mark.parametrize("local_first", [True, False])
def test_an_include_is_pasted_so_the_later_value_wins(tmp_path, caplog,
                                                      local_first: bool) -> None:
    """Blocks merge key by key; of two values, the one written later wins, with a warning."""
    (tmp_path / "hfi.yml").write_text(
        "experiment_id: planck_hfi\n"
        "bands:\n"
        "  Planck100GHz:\n"
        "    freq: 100.0\n"
        "    fwhm: 9.68\n"
        "  Planck143GHz:\n"
        "    freq: 143.0\n",
        encoding="utf-8",
    )
    include = "  ? !include hfi.yml\n"
    local = "  bands:\n    Planck100GHz:\n      fwhm: 10.0\n      lmax: 100\n"
    (tmp_path / "params.yml").write_text(
        "experiments:\n PlanckHFI:\n" + (local + include if local_first else include + local),
        encoding="utf-8",
    )

    params_dict = load_params(str(tmp_path / "params.yml"))

    hfi = params_dict["experiments"]["PlanckHFI"]
    assert hfi["bands"] == {"Planck100GHz": {"freq": 100.0, "fwhm": 9.68 if local_first else 10.0,
                                             "lmax": 100},
                            "Planck143GHz": {"freq": 143.0}}
    assert list(hfi) == (["bands", "experiment_id"] if local_first else ["experiment_id", "bands"])
    source = "hfi.yml" if local_first else "params.yml"
    assert f"experiments.PlanckHFI.bands.Planck100GHz.fwhm  ({source})" in caplog.text


def test_a_key_written_twice_in_one_block_is_an_error(tmp_path) -> None:
    """A copied band whose name was not changed is refused, with the line of the second one."""
    (tmp_path / "twice.yml").write_text(
        "bands:\n  WMAPKa:\n    freq: 32.0\n    fwhm: 30.0\n  WMAPKa:\n    freq: 33.0\n",
        encoding="utf-8")
    with pytest.raises(ValueError, match=r"twice.yml:5: 'WMAPKa' is written twice"):
        load_params(str(tmp_path / "twice.yml"))


def test_a_key_of_an_included_file_may_be_written_again(tmp_path, caplog) -> None:
    """Below an include, and in a nested block, a key written again replaces the included one."""
    (tmp_path / "inc.yml").write_text("bands:\n  WMAPKa: {freq: 32.0, fwhm: 30.0}\n",
                                      encoding="utf-8")
    (tmp_path / "params.yml").write_text(
        "? !include inc.yml\nbands:\n  WMAPKa:\n    freq: 33.0\n", encoding="utf-8")

    assert load_params(str(tmp_path / "params.yml")) == {"bands": {"WMAPKa": {"freq": 33.0,
                                                                              "fwhm": 30.0}}}
    assert "bands.WMAPKa.freq  (params.yml)" in caplog.text


def test_values_written_below_an_include_keep_its_key_order(tmp_path, caplog) -> None:
    """The detector order sets the columns of every per-detector array in the chain."""
    (tmp_path / "detectors.yml").write_text("d1: {gain: 1.0}\nd2: {gain: 2.0}\nd3: {gain: 3.0}\n",
                                            encoding="utf-8")
    (tmp_path / "params.yml").write_text(
        "detectors:\n  ? !include detectors.yml\n  d3: {gain: 5.0}\n  d2: {gain: 2.0}\n",
        encoding="utf-8")

    detectors = load_params(str(tmp_path / "params.yml"))["detectors"]

    assert list(detectors) == ["d1", "d2", "d3"]
    assert detectors["d3"] == {"gain": 5.0}
    # A value written again unchanged is not listed.
    assert "detectors.d3.gain  (params.yml)" in caplog.text
    assert "d2" not in caplog.text


def test_an_included_file_may_not_set_tod_processing(tmp_path) -> None:
    """The run's choices belong in the run file, also deep inside a band of an included file."""
    (tmp_path / "instrument.yml").write_text(
        "bands:\n  Band:\n    freq: 30.0\n    tod_processing:\n      mapmaker: bin\n",
        encoding="utf-8")
    (tmp_path / "params.yml").write_text(
        "experiments:\n  Exp:\n    ? !include instrument.yml\n    tod_processing:\n"
        "      mapmaker: CG\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"instrument.yml: a file included in an experiment "
                                         r"may not set tod_processing"):
        load_params(str(tmp_path / "params.yml"))

    # Also through a file that the instrument file includes.
    (tmp_path / "outer.yml").write_text("? !include instrument.yml\n", encoding="utf-8")
    (tmp_path / "params.yml").write_text("experiments:\n  Exp:\n    ? !include outer.yml\n",
                                         encoding="utf-8")
    with pytest.raises(ValueError, match=r"instrument.yml: a file included in an experiment"):
        load_params(str(tmp_path / "params.yml"))


@pytest.mark.parametrize("text", [
    "b: 2\n!include inc.yml\n",               # at the top level
    "b: 2\nx:\n  !include inc.yml\n",         # alone in a block
    "b: 2\nx:\n  !include inc.yml\n  c: 3\n", # followed by keys
    "b: 2\n- !include inc.yml\n",             # as a list item
    "b: 2\nx: !include inc.yml\n",            # as a value
])
def test_an_include_without_its_question_mark_gets_a_hint(tmp_path, text) -> None:
    """Each common way to forget the `? ` names the line and says how to write it."""
    (tmp_path / "inc.yml").write_text("a: 1\n", encoding="utf-8")
    (tmp_path / "params.yml").write_text(text, encoding="utf-8")
    line = next(i for i, l in enumerate(text.splitlines(), start=1) if "!include" in l)
    with pytest.raises(ValueError, match=rf"params.yml:{line}: write an include as `\? !include"):
        load_params(str(tmp_path / "params.yml"))


def test_a_valid_include_gets_no_hint_for_another_yaml_error(tmp_path) -> None:
    """`?  !include` (two spaces) is valid; a YAML error elsewhere keeps PyYAML's own message."""
    (tmp_path / "inc.yml").write_text("a: 1\n", encoding="utf-8")
    (tmp_path / "params.yml").write_text("x:\n  ?  !include inc.yml\nb: [1, 2\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        load_params(str(tmp_path / "params.yml"))


def test_a_run_file_may_include_a_base_run_file(tmp_path) -> None:
    """A base run file included at the top may set tod_processing; the run file's values win."""
    (tmp_path / "base.yml").write_text(
        "output: {dir: base}\nexperiments:\n  Exp:\n    tod_processing:\n"
        "      abs_gain: {enabled: true}\n", encoding="utf-8")
    (tmp_path / "params.yml").write_text("? !include base.yml\noutput: {dir: variant}\n",
                                         encoding="utf-8")

    params_dict = load_params(str(tmp_path / "params.yml"))

    assert params_dict == {"output": {"dir": "variant"}, "experiments": {"Exp": {
        "tod_processing": {"abs_gain": {"enabled": True}}}}}


def test_disable_deletes_a_key_also_when_it_came_from_an_included_file(tmp_path) -> None:
    (tmp_path / "maps.yml").write_text(
        "WMAPKa:\n  freq: 33.0\nWMAPQ:\n  freq: 41.0\n", encoding="utf-8")
    (tmp_path / "params.yml").write_text(
        "bands:\n"
        "  ? !include maps.yml\n"
        "  WMAPKa: !disable\n"
        "  Haslam: !disable\n"
        "  Planck857GHz:\n"
        "    freq: 857.0\n"
        "    fwhm: !disable\n"
        "  Planck545GHz: !disable   # Its block stays in the file, but is left out.\n"
        "    freq: 545.0\n"
        "    tod_processing:\n"
        "      abs_gain: {calibrate_against: sky}\n",
        encoding="utf-8",
    )

    params_dict = load_params(str(tmp_path / "params.yml"))
    strip_disabled(params_dict)

    assert params_dict == {"bands": {"WMAPQ": {"freq": 41.0}, "Planck857GHz": {"freq": 857.0}}}


def test_empty_local_block_keeps_included_keys(tmp_path) -> None:
    """Commenting out all lines under a block header leaves the included block intact."""
    (tmp_path / "inst.yml").write_text("bands:\n  A:\n    freq: 30.0\n    fwhm: 10.0\n",
                                       encoding="utf-8")
    (tmp_path / "params.yml").write_text(
        "experiments:\n  EXP:\n    ? !include inst.yml\n    bands:\n      A:\n        # freq: 44\n",
        encoding="utf-8")

    params_dict = load_params(str(tmp_path / "params.yml"))

    assert params_dict["experiments"]["EXP"]["bands"]["A"] == {"freq": 30.0, "fwhm": 10.0}


def test_yaml_1_2_booleans_and_leading_zero_numbers(tmp_path) -> None:
    """`off`/`on`/`yes`/`no` and `010` stay strings, while `true`/`false` and `0b`/`0x` parse."""
    (tmp_path / "params.yml").write_text(
        "a: off\nb: on\nc: yes\nd: no\ne: true\nf: False\ng: 010\nh: 070\n"
        "i: 0\nj: 0b1010\nk: 0x1f\nl: 0o10\n",
        encoding="utf-8")

    params_dict = load_params(str(tmp_path / "params.yml"))

    assert params_dict == {
        "a": "off", "b": "on", "c": "yes", "d": "no",
        "e": True, "f": False, "g": "010", "h": "070",
        "i": 0, "j": 10, "k": 31, "l": 8,
    }
    assert yaml.safe_load("off") is False  # PyYAML's SafeLoader itself is untouched.


def test_set_overrides_handle_disable_empty_blocks_and_bad_syntax(tmp_path) -> None:
    (tmp_path / "params.yml").write_text(
        "gibbs:\n  seed: 1\ncompsep:\n  cg_sampling_groups:\n    # empty block\n",
        encoding="utf-8")

    with pytest.raises(ValueError, match="expected 'path.to.key=value'"):
        load_params(str(tmp_path / "params.yml"), ("gibbs.seed",))
    with pytest.raises(ValueError, match="expected 'path.to.key=value'"):
        load_params(str(tmp_path / "params.yml"), ("gibbs..seed=1",))

    tree = load_params(
        str(tmp_path / "params.yml"),
        ("compsep.cg_sampling_groups.amps.max_iter=50", "gibbs.seed=!disable"))
    strip_disabled(tree)
    assert tree["compsep"]["cg_sampling_groups"]["amps"]["max_iter"] == 50
    assert "seed" not in tree["gibbs"]

    # A block given on the command line merges key by key, as in a file.
    tree = load_params(str(tmp_path / "params.yml"), ("gibbs={num_iterations: 3}",))
    assert tree["gibbs"] == {"seed": 1, "num_iterations": 3}

    # A path through a value replaces the value; the registry check then names the problem.
    tree = load_params(str(tmp_path / "params.yml"), ("gibbs.seed.x=1",))
    with pytest.raises(ValueError, match=r"'gibbs.seed' is \{'x': 1\}, but must be of type int"):
        resolve_params(tree)


def test_nested_includes_resolve_relative_to_their_own_file(tmp_path) -> None:
    """An included file may itself include, with paths relative to its own directory."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "detectors.yml").write_text("det_1:\n  gain: 1.0\n", encoding="utf-8")
    (tmp_path / "sub" / "band.yml").write_text(
        'freq: 30.0\ndetectors:\n  ? !include "../shared/detectors.yml"\n', encoding="utf-8",
    )
    (tmp_path / "params.yml").write_text('band:\n  ? !include "sub/band.yml"\n', encoding="utf-8")

    params_dict = load_params(str(tmp_path / "params.yml"))

    assert params_dict == {"band": {"freq": 30.0, "detectors": {"det_1": {"gain": 1.0}}}}


def test_include_paths_expand_home_and_environment_variables(tmp_path, monkeypatch) -> None:
    """An include path may start with `~` or `$HOME`, which must point to the home directory."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    home_params = tmp_path / "home" / "params"
    home_params.mkdir(parents=True)
    (home_params / "wmap.yml").write_text("WMAPKa:\n  freq: 33.0\n", encoding="utf-8")
    (home_params / "lfi.yml").write_text("LFI30:\n  freq: 28.4\n", encoding="utf-8")
    (tmp_path / "params.yml").write_text(
        'bands:\n  ? !include "~/params/wmap.yml"\n  ? !include $HOME/params/lfi.yml\n',
        encoding="utf-8",
    )

    params_dict = load_params(str(tmp_path / "params.yml"))

    assert params_dict == {"bands": {"WMAPKa": {"freq": 33.0}, "LFI30": {"freq": 28.4}}}


def test_yaml_errors_name_the_included_file_and_its_line(tmp_path) -> None:
    """A syntax error inside an included file must name that file and its line, not the main one."""
    (tmp_path / "bands.yml").write_text(
        "# Two bands.\nWMAPKa:\n  freq: 33.0\n   fwhm: 39.6\n", encoding="utf-8",
    )
    (tmp_path / "params.yml").write_text(
        "general:\n  nside: 512\nbands:\n  ? !include \"bands.yml\"\n", encoding="utf-8",
    )

    with pytest.raises(yaml.YAMLError) as err:
        load_params(str(tmp_path / "params.yml"))

    # PyYAML counts lines from 1 in its messages; line 4 is the over-indented `fwhm`.
    assert f'in "{tmp_path / "bands.yml"}", line 4' in str(err.value)


def test_numbers_with_an_exponent_are_read_as_numbers(tmp_path) -> None:
    """Plain PyYAML reads `1e6` and `1.0e4` as text, since YAML 1.1 needs a dot and a sign."""
    (tmp_path / "params.yml").write_text(
        "a: 1e6\nb: 1e-6\nc: 1.0e4\nd: 2.5E+3\ndetector: 100-1a\nversion: '1e6'\n",
        encoding="utf-8")

    params_dict = load_params(str(tmp_path / "params.yml"))

    assert params_dict == {"a": 1e6, "b": 1e-6, "c": 1e4, "d": 2.5e3, "detector": "100-1a",
                           "version": "1e6"}
    assert all(isinstance(params_dict[key], float) for key in "abcd")


def test_an_include_with_a_value_is_rejected(tmp_path) -> None:
    (tmp_path / "sub.yml").write_text("name: sub\n", encoding="utf-8")
    for value in ("other.yml", "{freq: 30.0}"):
        (tmp_path / "params.yml").write_text(f"a:\n  ? !include sub.yml\n  : {value}\n",
                                             encoding="utf-8")
        with pytest.raises(ValueError, match=r"params.yml:2: `\? !include <path>` takes no value"):
            load_params(str(tmp_path / "params.yml"))


def test_unknown_tags_are_rejected(tmp_path) -> None:
    (tmp_path / "sub.yml").write_text("name: sub\n", encoding="utf-8")
    cases = {
        "old.yml": ("bands:\n  !import sub.yml\n", yaml.YAMLError, "!import"),
        "scalar.yml": ("nside: !int 512\n", yaml.YAMLError, "!int"),
        "block.yml": ("bands: !band\n  freq: 30.0\n", yaml.YAMLError, "unknown tag !band"),
        "in_list.yml": ("poles:\n  - !disable\n", yaml.YAMLError, "!disable"),
    }
    for name, (text, error, message) in cases.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        with pytest.raises(error, match=message):
            load_params(str(tmp_path / name))

    # An unknown tag in an included file is an error too.
    (tmp_path / "params.yml").write_text("a:\n  ? !include block.yml\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError, match="unknown tag !band"):
        load_params(str(tmp_path / "params.yml"))


def test_circular_includes_are_rejected(tmp_path) -> None:
    (tmp_path / "a.yml").write_text("a:\n  ? !include b.yml\n", encoding="utf-8")
    (tmp_path / "b.yml").write_text("b:\n  ? !include a.yml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Circular !include chain"):
        load_params(str(tmp_path / "a.yml"))


def test_load_params_rejects_missing_files_and_non_mapping_roots(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="nothere.yml"):
        load_params(str(tmp_path / "nothere.yml"))

    (tmp_path / "params.yml").write_text("a:\n  ? !include nothere.yml\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="nothere.yml"):
        load_params(str(tmp_path / "params.yml"))

    parameter_file = tmp_path / "list.yml"
    parameter_file.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a YAML mapping"):
        load_params(str(parameter_file))


def test_params_from_dict_resolves_and_keeps_block_names() -> None:
    params = params_from_dict({**BASE, "experiments": {"Example": {"bands": {"A": BAND}}}})

    assert params.experiments.Example._name == "Example"
    assert params.experiments.Example.bands.A.tod_processing.abs_gain.mask_threshold == 0.5


@pytest.mark.parametrize("option", ["--parameter-file", "--parameter_file"])
def test_commander_command_line_accepts_both_parameter_option_spellings(
    monkeypatch, option: str,
) -> None:
    from commander4.cli import parse_command_line

    monkeypatch.setattr(sys, "argv", ["commander4", option, "params.yml"])

    assert parse_command_line().parameter_file == "params.yml"


def test_simgen_uses_the_shared_loader_without_rewriting_component_fields(tmp_path) -> None:
    from simgen.config import load_params as load_simgen_params

    parameter_file = tmp_path / "sim.yml"
    parameter_file.write_text(
        "components:\n  Dust:\n    nu0: 353\n", encoding="utf-8",
    )

    params, params_dict = load_simgen_params(str(parameter_file))

    assert params.components.Dust.nu0 == 353
    assert "nu_ref" not in params.components.Dust
    assert "nu_ref" not in params_dict["components"]["Dust"]
