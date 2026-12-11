#!/usr/bin/env python3
"""IMU timing and mounting calibration from a rosbag.

Run with the workspace sourced (needs rosbag2_py and py_pkg):

    tools/calib/imu_calib.py timing   BAG [--plot-dir DIR]
    tools/calib/imu_calib.py relative BAG [--left-mount-rpy R P Y]
    tools/calib/imu_calib.py mount    BAG --run START END AXIS [--run ...] [--imu left]
                                          [--prior-rpy R P Y]

timing    Step 0 of the test order (config/estimation_parameters.txt): sample
          interval statistics per topic (rate, jitter, gaps, bursts), header
          stamp vs bag receive time, and the left/right IMU clock offset from
          the cross-correlation of the angular-rate magnitudes.
relative  Left vs right IMU orientation: least-squares rotation (Kabsch /
          Wahba) of their angular velocities. Record while rotating the
          vehicle about several axes (roll, pitch and yaw, by hand).
mount     IMU vs base_link: rotation axis measured during runs about known
          body axes. --run START END AXIS uses the samples between START and
          END seconds from the bag start, rotated about body AXIS (x, y, z,
          or three numbers "1,0,0"). Two non-parallel axes (roll cradle about
          x + turntable about z) give all three angles; one axis corrects the
          prior (CAD) mounting in two angles (a run about x fixes yaw and
          pitch of the mounting).

The math is in py_pkg/calib/imu_alignment.py (unit-tested). Results are
printed as YAML for config/sensor_calibration.yaml; keep the printout and the
plots in the calibration report (config/calibration_reports/).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict

import numpy as np
from py_pkg.calib.imu_alignment import (
    axis_spread,
    estimate_time_offset,
    interval_stats,
    matrix_to_rpy,
    mount_from_axes,
    principal_axis,
    relative_rotation,
    rotation_angle,
)
from py_pkg.rotation import rpy_to_matrix

LEFT, RIGHT = "/imu/left", "/imu/right"
TIMING_TOPICS = (LEFT, RIGHT, "/imu/filtered", "/external/pressure", "/depth")


# ---------------------------------------------------------------------------
# Bag reading
# ---------------------------------------------------------------------------


def read_bag(path: str, topics: set[str]) -> dict[str, dict[str, np.ndarray]]:
    """{topic: {"recv": (N,), "stamp": (N,) or None, "gyro": (N,3), "accel": (N,3)}}."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=path, storage_id=""),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    wanted = [t for t in topics if t in types]
    reader.set_filter(rosbag2_py.StorageFilter(topics=wanted))
    classes = {t: get_message(types[t]) for t in wanted}

    raw: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    while reader.has_next():
        topic, data, recv_ns = reader.read_next()
        msg = deserialize_message(data, classes[topic])
        r = raw[topic]
        r["recv"].append(recv_ns * 1e-9)
        header = getattr(msg, "header", None)
        if header is not None:
            r["stamp"].append(header.stamp.sec + header.stamp.nanosec * 1e-9)
        if hasattr(msg, "angular_velocity"):
            w, a = msg.angular_velocity, msg.linear_acceleration
            r["gyro"].append((w.x, w.y, w.z))
            r["accel"].append((a.x, a.y, a.z))
    out = {}
    for topic, r in raw.items():
        out[topic] = {k: np.array(v, dtype=float) for k, v in r.items()}
        if "stamp" in out[topic] and not np.any(out[topic]["stamp"] > 0):
            del out[topic]["stamp"]  # unstamped (all zero)
    missing = topics - set(out)
    if missing:
        print(f"# not in bag (or no messages): {sorted(missing)}", file=sys.stderr)
    return out


def _time(series: dict[str, np.ndarray]) -> np.ndarray:
    """Header stamp if the topic has one, else bag receive time."""
    return series["stamp"] if "stamp" in series else series["recv"]


def _rpy_deg(R: np.ndarray) -> list[float]:
    return [round(math.degrees(a), 3) for a in matrix_to_rpy(R)]


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_timing(args) -> None:
    bag = read_bag(args.bag, set(TIMING_TOPICS))
    print("# Step 0: timing")
    for topic in TIMING_TOPICS:
        if topic not in bag:
            continue
        s = bag[topic]
        src = "header stamp" if "stamp" in s else "receive time (no header)"
        st = interval_stats(_time(s), args.gap_factor)
        print(f"\n{topic}  ({src})")
        print(f"  samples {st.samples}, rate {st.rate_hz:.1f} Hz, median dt {st.median_s * 1e3:.2f} ms")
        print(
            f"  dt p1 {st.p01_s * 1e3:.2f} ms, p99 {st.p99_s * 1e3:.2f} ms, max {st.max_s * 1e3:.1f} ms, "
            f"std {st.std_s * 1e3:.2f} ms"
        )
        print(f"  gaps (> {args.gap_factor:g} x median) {st.gaps}, bursts (< median / {args.gap_factor:g}) {st.bursts}")
        if "stamp" in s:
            lat = s["recv"] - s["stamp"]
            print(
                f"  receive - stamp: median {np.median(lat) * 1e3:.1f} ms, "
                f"p99 {np.percentile(lat, 99) * 1e3:.1f} ms (clock offset + transport latency)"
            )
        if args.plot_dir:
            _plot_intervals(args.plot_dir, topic, _time(s))

    if LEFT in bag and RIGHT in bag:
        l, r = bag[LEFT], bag[RIGHT]
        offset, corr = estimate_time_offset(
            _time(l), np.linalg.norm(l["gyro"], axis=1), _time(r), np.linalg.norm(r["gyro"], axis=1), args.max_lag
        )
        print(f"\nleft/right clock offset: add {offset * 1e3:+.2f} ms to the right stamps (correlation {corr:.3f})")
        if corr < 0.8:
            print("  low correlation: record with more (and varied) rotation")
    print(
        "\nIMU vs pressure: /external/pressure has no header, compare receive times of a sharp"
        "\nvertical event (see estimation_parameters.txt, test step 0)."
    )


def _plot_intervals(plot_dir: str, topic: str, t: np.ndarray) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed, no plot)")
        return
    os.makedirs(plot_dir, exist_ok=True)
    dt_ms = np.diff(np.sort(t)) * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].hist(dt_ms, bins=200, log=True)
    ax[0].set_xlabel("sample interval [ms]")
    ax[0].set_ylabel("count")
    ax[1].plot(t[1:] - t[0], dt_ms, ".", ms=1)
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel("interval [ms]")
    fig.suptitle(topic)
    fig.tight_layout()
    name = os.path.join(plot_dir, "intervals" + topic.replace("/", "_") + ".png")
    fig.savefig(name, dpi=120)
    plt.close(fig)
    print(f"  plot: {name}")


def cmd_relative(args) -> None:
    bag = read_bag(args.bag, {LEFT, RIGHT})
    l, r = bag[LEFT], bag[RIGHT]
    offset = args.right_offset
    if offset is None:
        offset, corr = estimate_time_offset(
            _time(l), np.linalg.norm(l["gyro"], axis=1), _time(r), np.linalg.norm(r["gyro"], axis=1), args.max_lag
        )
        print(f"# right clock offset {offset * 1e3:+.2f} ms (correlation {corr:.3f})")
    spread = axis_spread(l["gyro"], args.min_rate)
    print(f"# axis spread {spread:.3f} (want > 0.05: rotate about more than one axis)")
    fit = relative_rotation(_time(l), l["gyro"], _time(r), r["gyro"], args.min_rate, offset)
    R_left = rpy_to_matrix(*np.radians(args.left_mount_rpy))
    R_right = R_left @ fit.rotation.T
    print(f"# {fit.samples} samples, residual RMS {fit.residual_rms_radps:.4f} rad/s")
    print(f"# right relative to left: {_rpy_deg(fit.rotation.T)} deg (rpy of the right frame in the left frame)")
    print("imu_prefilter_node:\n  ros__parameters:")
    print(f"    left:\n      mount_rpy_deg: {[float(v) for v in args.left_mount_rpy]}")
    print(f"    right:\n      mount_rpy_deg: {_rpy_deg(R_right)}")


def _axis(text: str) -> np.ndarray:
    named = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
    if text.lower() in named:
        return np.array(named[text.lower()], dtype=float)
    return np.array([float(v) for v in text.split(",")], dtype=float)


def cmd_mount(args) -> None:
    topic = LEFT if args.imu == "left" else RIGHT
    s = read_bag(args.bag, {topic})[topic]
    t = _time(s)
    t_rel = t - t[0]
    measured, body = [], []
    for start, end, axis in args.run:
        sel = (t_rel >= float(start)) & (t_rel <= float(end))
        d, purity = principal_axis(s["gyro"][sel], args.min_rate)
        measured.append(d)
        body.append(_axis(axis))
        print(f"# run {start}-{end} s about {axis}: IMU axis {np.round(d, 4).tolist()}, purity {purity:.3f}")
        if purity < 0.95:
            print("#   purity < 0.95: the run was not about a single axis")
    prior = rpy_to_matrix(*np.radians(args.prior_rpy))
    fit = mount_from_axes(measured, body, prior)
    kind = "full 3-DOF fit" if fit.full else "prior corrected about one axis (third angle from the prior)"
    print(f"# {kind}; residuals {[round(v, 3) for v in fit.residual_deg]} deg")
    print(f"# change from prior: {math.degrees(rotation_angle(fit.rotation @ prior.T)):.2f} deg")
    print("imu_prefilter_node:\n  ros__parameters:")
    print(f"    {args.imu}:\n      mount_rpy_deg: {_rpy_deg(fit.rotation)}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("timing", help="sample intervals, latency, left/right clock offset")
    t.add_argument("bag")
    t.add_argument("--gap-factor", type=float, default=3.0)
    t.add_argument("--max-lag", type=float, default=0.5, help="s, left/right offset search range")
    t.add_argument("--plot-dir")
    t.set_defaults(func=cmd_timing)

    r = sub.add_parser("relative", help="left vs right IMU orientation")
    r.add_argument("bag")
    r.add_argument("--left-mount-rpy", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("R", "P", "Y"))
    r.add_argument("--min-rate", type=float, default=0.2, help="rad/s, ignore slower samples")
    r.add_argument("--right-offset", type=float, help="s, skip the offset estimate")
    r.add_argument("--max-lag", type=float, default=0.5)
    r.set_defaults(func=cmd_relative)

    m = sub.add_parser("mount", help="IMU vs base_link from runs about known body axes")
    m.add_argument("bag")
    m.add_argument("--run", nargs=3, action="append", required=True, metavar=("START", "END", "AXIS"))
    m.add_argument("--imu", choices=("left", "right"), default="left")
    m.add_argument("--prior-rpy", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("R", "P", "Y"))
    m.add_argument("--min-rate", type=float, default=0.2)
    m.set_defaults(func=cmd_mount)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
