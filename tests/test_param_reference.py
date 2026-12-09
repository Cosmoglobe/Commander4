"""The reference parameter file and `c4-explain-param`, both written from the registry."""
from pathlib import Path

import pytest

from commander4.parameters.document import explain, template


def test_param_reference_is_current() -> None:
    """params/param_reference.yml is what `c4-explain-param` writes from today's registry."""
    assert Path("params/param_reference.yml").read_text() == template() + "\n", \
        "The registry changed: run `c4-explain-param > params/param_reference.yml`."


def test_explain() -> None:
    """explain finds a parameter through user-chosen names and a component's class."""
    assert explain("gibbs.seed").startswith("gibbs.seed (default 1995)\n")
    assert "(required)" in explain("components.dust.ThermalDust.T")
    assert "[K]" in explain("components.dust.ThermalDust.T")
    assert "One of: CMB" in explain("components.dust.component_class")
    # A band key may be written on the experiment, and a block lists its keys.
    assert "One of:" in explain("experiments.LFI.tod_processing.mapmaker")
    assert "Its parameters: <name>" in explain("experiments")
    with pytest.raises(KeyError, match="ThermalDust"):
        explain("components.dust.Dust")
    with pytest.raises(KeyError, match="not a block"):
        explain("gibbs.seed.foo")
    # The registry's own keys `_doc` and `_any_name` are not parameters.
    with pytest.raises(KeyError, match="'_doc' is not a parameter"):
        explain("gibbs._doc")
