"""
Centralized topic definitions for UUV system.

Single source of truth for all topic names.

Example:
-------
    from uuv_ros_core.topics import UUVTopics

    self.publisher = self.create_publisher(
        Float32, UUVTopics.BCU_FLOW_RATE, 10
    )

"""


class UUVTopics:
    """Topic constants for UUV system."""

    # Internal sensors
    INTERNAL_TEMPERATURE = "/internal/temperature"
    INTERNAL_PRESSURE = "/internal/pressure"
    INTERNAL_LEAK = "/internal/leak"

    # External sensors
    EXTERNAL_TEMPERATURE = "/external/temperature"
    EXTERNAL_PRESSURE = "/external/pressure"
    # Practical salinity (PSU). Stage 1: hardcoded on the embedded side until
    # the salinity sensor exists.
    EXTERNAL_SALINITY = "/external/salinity"

    # Buoyancy Control Unit (BCU)
    BCU_PRESSURE = "/bcu/pressure"
    BCU_VOLUME = "/bcu/volume"
    BCU_FLOW_RATE = "/bcu/flow_rate"
    BCU_VALVES = "/bcu/valves"
    BCU_RPM = "/bcu/rpm"
    BCU_FEEDBACK_RPM = "/bcu/feedback/rpm"
    BCU_FEEDBACK_VALVES = "/bcu/feedback/valves"

    # Attitude Control Unit (ACU)
    ACU_PITCH = "/acu/pitch"
    ACU_ROLL = "/acu/roll"
    ACU_FEEDBACK_OFFSET = "/acu/feedback/offset"
    ACU_FEEDBACK_ANGLE = "/acu/feedback/angle"

    # IMU data. IMU is the single legacy stream stm_com and the sim bridge
    # still publish; the estimation front-end reads the two BMI088 streams
    # IMU_LEFT / IMU_RIGHT and merges them into IMU_FILTERED (base_link).
    IMU = "/imu"
    IMU_LEFT = "/imu/left"
    IMU_RIGHT = "/imu/right"
    IMU_FILTERED = "/imu/filtered"
    MAGNETOMETER = "/magnetometer"

    # Position estimation (Stage 1). salinity_node is the single pressure ->
    # metres conversion point (DEPTH, positive down) and publishes the water
    # density used for it; attitude_node fuses IMU_FILTERED + MAGNETOMETER +
    # DEPTH into ESTIMATION_ATTITUDE, the control nodes' feedback source.
    DEPTH = "/depth"
    WATER_DENSITY = "/water/density"
    ESTIMATION_ATTITUDE = "/estimation/attitude"

    # Navigation and control
    POSITION_TARGET = "/position/target"
    # DEPRECATED: no longer published. attitude_node now publishes
    # ESTIMATION_ATTITUDE (depth in m); bcu_node, acu_node, pathfinding and
    # the MQTT bridge still subscribe here until they are migrated.
    POSITION_ESTIMATION = "/position/estimation"
    PATH = "/path"
    COMMAND = "/command"
    # Published once (latched) by pathfinding when the active mission's
    # is_done fires; consumed by the sim run watchdog.
    MISSION_COMPLETE = "/mission/complete"

    # Operator initialization. One latched message carries the pre-dive
    # registrations (surface pressure + tank empty/full endpoints) -- a
    # single topic because the UI registers all three atomically with one
    # button, so consumers can never see a torn empty/full pair.
    DIVE_INIT = "/init/dive"

    # Debug / bench overrides
    DEBUG_BCU_RPM = "/debug/bcu/rpm"
    DEBUG_BCU_RPM_UNTIL_PRESSURE = "/debug/bcu/rpm_until_pressure"
    DEBUG_BCU_VALVES = "/debug/bcu/valves"
    DEBUG_ACU_PITCH = "/debug/acu/pitch"
    DEBUG_ACU_ROLL = "/debug/acu/roll"
    DEBUG_EMERGENCY_SURFACE = "/debug/emergency_surface"
    # All-stop for the debug nodes: zero RPM, close valves, neutral ACU, cancel
    # any emergency surface, then go silent. Published by the operator's red
    # Reset button. The mission/controller stop rides /command=false instead.
    DEBUG_RESET = "/debug/reset"

    # The BCU manual-drive command surfaces: a message on any of these means a
    # debug/operator path (bcu_debug, or the lifeguard's auto emergency-surface)
    # is actively driving the BCU wire. bcu_node subscribes to the whole group to
    # yield the wire while one is in flight. DEBUG_RESET is deliberately excluded:
    # a reset silences bcu_debug rather than driving the wire, so bcu_node should
    # still emit its safe-stop burst then.
    BCU_MANUAL_DRIVE_TOPICS = (
        DEBUG_BCU_RPM,
        DEBUG_BCU_RPM_UNTIL_PRESSURE,
        DEBUG_BCU_VALVES,
        DEBUG_EMERGENCY_SURFACE,
    )

    # System status
    # Per-subsystem health, one DiagnosticArray published by the liveness node
    # from a freshness watchdog over the steady glider-side feedback/sensor
    # streams.
    STATUS_LIVENESS = "/status/liveness"

    # Sim-only ground truth: per-timestamp anomaly label broadcast by the
    # anomaly_label_bridge and recorded into every bag. Never routed
    # through any fault/comms gate — it must stay intact precisely when
    # the faulted streams go quiet.
    ANOMALY_LABEL = "/anomaly/label"

    # Sim-only bringup-ready flag: latched true by the nautilus_hal
    # sim_ready_gate once every required node is discovered and the
    # (paused-spawned) Gazebo world has been unpaused and verified
    # stepping. auto_mission holds the mission start until it lands, so
    # a sweep run can never begin while part of the graph is still
    # coming up. Never published on hardware.
    SIM_READY = "/sim/ready"
