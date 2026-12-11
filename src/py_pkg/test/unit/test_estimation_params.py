"""Tier 1 checks that the estimation parameter files match the nodes.

ROS 2 silently ignores a YAML key that the node never declares, and on Jazzy
refuses to start a node when a value has the wrong type (``1`` for a double).
Both are easy to introduce while editing a calibration file by hand, so the
shipped files are checked here against each node's ``PARAMS`` table, as is
the parameter description file.
"""

from pathlib import Path

import pytest
import yaml
from py_pkg.attitude import attitude_node
from py_pkg.imu_prefilter import imu_prefilter
from py_pkg.salinity import salinity_node
from py_pkg.uuv_ros_core.params import same_param_type

CONFIG = Path(__file__).resolve().parents[2] / "config"
YAML_FILES = ("estimation.yaml", "sensor_calibration.yaml")
NODES = {
    imu_prefilter.NODE_NAME: imu_prefilter.PARAMS,
    salinity_node.NODE_NAME: salinity_node.PARAMS,
    attitude_node.NODE_NAME: attitude_node.PARAMS,
}


def _flatten(d, prefix=""):
    """{'left': {'accel_bias': x}} -> {'left.accel_bias': x}, like ROS does."""
    out = {}
    for k, v in d.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{name}."))
        else:
            out[name] = v
    return out


def _yaml_params():
    """(file, node, name) -> value over both files."""
    out = {}
    for fname in YAML_FILES:
        data = yaml.safe_load((CONFIG / fname).read_text())
        for node, body in data.items():
            for name, value in _flatten(body["ros__parameters"]).items():
                out[(fname, node, name)] = value
    return out


def test_only_known_nodes():
    nodes = {node for (_, node, _) in _yaml_params()}
    assert nodes <= set(NODES)


@pytest.mark.parametrize("key,value", list(_yaml_params().items()), ids=lambda x: str(x))
def test_yaml_key_declared_with_right_type(key, value):
    _, node, name = key
    declared = {p.name: p for p in NODES[node]}
    assert name in declared, f"{name!r} is not a parameter of {node}"
    assert same_param_type(declared[name].default, value), (
        f"{node}.{name}: {value!r} does not match the declared type of "
        f"{declared[name].default!r} (write floats as 1.0, not 1)"
    )


def test_every_parameter_set_in_exactly_one_file():
    seen = {}
    for fname, node, name in _yaml_params():
        seen.setdefault((node, name), []).append(fname)
    for node, params in NODES.items():
        for p in params:
            assert len(seen.get((node, p.name), [])) == 1, f"{node}.{p.name}: {seen.get((node, p.name))}"


def test_parameter_description_lists_every_parameter():
    text = (CONFIG / "estimation_parameters.txt").read_text()
    missing = [
        p.name.split(".", 1)[-1] if p.name.startswith(("left.", "right.")) else p.name
        for params in NODES.values()
        for p in params
    ]
    missing = [n for n in missing if n not in text]
    assert not missing, f"not described in estimation_parameters.txt: {missing}"
