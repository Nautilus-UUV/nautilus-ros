"""Declarative ROS parameter tables for the py_pkg nodes.

A node lists its parameters once as a tuple of :class:`Param` (name, default,
unit, description). :func:`declare_params` declares every entry read-only with
its description, then returns the resolved values as a plain dict.

Keeping the table as data (not scattered ``declare_parameter`` calls) lets the
Tier 1 tests check the shipped YAML files against it: a misspelled key in a
parameter file would otherwise be silently ignored by ROS, and an ``0`` where a
``0.0`` is expected fails at node start-up on Jazzy (integer vs double type).

The defaults here are the values a node runs with when no parameter file is
loaded (e.g. the Tier 2 tests). The YAML files under ``config/`` are what the
launch file loads on the vehicle and are the place to tune.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rcl_interfaces.msg import ParameterDescriptor

ParamValue = bool | int | float | str | list[float] | list[int] | list[str]


@dataclass(frozen=True)
class Param:
    """One ROS parameter: name, default value, unit and a short explanation."""

    name: str
    default: ParamValue
    unit: str
    description: str

    def __post_init__(self) -> None:
        # An empty list has no element type, so ROS can't infer the parameter
        # type from it. Every list default must hold at least one element.
        if isinstance(self.default, list) and not self.default:
            raise ValueError(f"parameter {self.name!r}: list default must not be empty")


def declare_params(node, params: Sequence[Param]) -> dict[str, Any]:
    """Declare ``params`` on ``node`` (read-only) and return name -> value."""
    for p in params:
        unit = f" [{p.unit}]" if p.unit else ""
        node.declare_parameter(
            p.name,
            p.default,
            ParameterDescriptor(description=f"{p.description}{unit}", read_only=True),
        )
    return {p.name: node.get_parameter(p.name).value for p in params}


def same_param_type(default: ParamValue, value: Any) -> bool:
    """True if ``value`` (e.g. parsed from YAML) has the ROS type of ``default``.

    Mirrors how rclpy types a parameter: bool, int, float and str are distinct
    (an int is NOT accepted where a double is declared), and arrays must match
    in element type.
    """

    def scalar_kind(x: Any) -> type | None:
        for t in (bool, int, float, str):  # bool first: bool is an int subclass
            if isinstance(x, t):
                return t
        return None

    if isinstance(default, list):
        if not isinstance(value, list) or not value:
            return False
        kind = scalar_kind(default[0])
        return all(scalar_kind(v) is kind for v in value)
    return scalar_kind(value) is scalar_kind(default)
