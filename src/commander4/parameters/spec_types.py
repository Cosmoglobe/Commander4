"""The record types the parameter registry is written with (see `parameters/spec/`).

The registry is a nested dictionary with the shape of the parameter file. A value is one of:

    P(...)        one parameter: its default, its explanation, and what values it accepts
    dict(...)     a block of parameters, i.e. a nested mapping in the parameter file
    Switch(...)   a block whose legal keys depend on one of its keys (e.g. on `component_class`)

Two keys of a block have a special meaning. Both start with `_`, which no parameter does:

    _any_name     stands for any name the user chooses (a band, a component, a sampling group)
    _doc          holds the explanation of the block itself
"""
from dataclasses import dataclass
from typing import Any


class _Required:
    """The default of a parameter that has none: the parameter file must give a value."""
    def __repr__(self) -> str:
        return "REQUIRED"


REQUIRED = _Required()
ANY_NAME = "_any_name"
DOC = "_doc"


@dataclass
class P:
    """One parameter of the parameter file.

    Attributes:
        default: The value used when the parameter file gives none, or REQUIRED. None means what
            `doc` says: the parameter is not used, or its value follows from other parameters.
            None is always a legal value of a parameter whose default is None.
        doc: What the parameter means, with its unit in brackets, e.g. "[GHz]".
        type: The Python type of the value, or a tuple of types. Left out when it is the type of
            the default. An int is accepted where a float is expected.
        choices: The legal values, if there are only a few.
        per_pol: The value is one number, or an [I, QU] pair.
        path: The value is a file path. `~` and environment variables are expanded.
    """
    default: Any
    doc: str
    type: Any = None
    choices: tuple | None = None
    per_pol: bool = False
    path: bool = False


@dataclass
class Switch:
    """A block whose legal keys depend on the value of one of its own keys.

    Example: the keys of a component depend on its `component_class`:

        Switch(on="component_class", entry=P(REQUIRED, "...", choices=("CMB", "ThermalDust")),
               cases={"CMB": dict(lmax=...), "ThermalDust": dict(lmax=..., beta=...)})

    Attributes:
        on: The key that decides, e.g. "component_class".
        entry: The registry entry of that key.
        cases: The other keys of the block, for each value of `on`.
    """
    on: str
    entry: P
    cases: dict

    def case(self, value) -> dict:
        """The registry block of a block whose key `on` has this value."""
        return {self.on: self.entry, **self.cases[value]}
