"""Every maintained Commander4 parameter file must pass `c4-check-params`."""

from pathlib import Path

from commander4.standalone_tools.check_params import check_parameter_file


def test_all_commander_parameter_files_validate() -> None:
    parameter_files = []
    for path in Path("params").rglob("*.yml"):
        # The reference lists every parameter, with REQUIRED for values; it is not a file to run.
        if path.name == "param_reference.yml":
            continue
        if any(line.startswith("gibbs:") for line in path.read_text().splitlines()):
            parameter_files.append(path)

    failures = []
    for path in sorted(parameter_files):
        try:
            check_parameter_file(str(path))
        except Exception as error:
            failures.append(f"{path}: {type(error).__name__}: {error}")

    assert parameter_files
    assert failures == []
