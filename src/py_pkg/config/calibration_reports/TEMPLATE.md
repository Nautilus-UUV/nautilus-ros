# Calibration report: <test> (YYYY-MM-DD)

Copy this file to `config/calibration_reports/YYYY-MM-DD_<test>/README.md`
and put the plots and the tool output next to it. Procedure and test numbers:
`config/estimation_parameters.txt`.

## Setup

| Item | Value |
| --- | --- |
| Date, operator | |
| Test (step no. in estimation_parameters.txt) | |
| Vehicle state (assembled, masses position, pump on/off, on foam / cradle / turntable / in water) | |
| Temperature at start / end (sensor, where) | |
| BMI088 firmware: accel range, gyro range, output data rate, internal filter bandwidth | |
| Firmware / software version (git commit of nautilus-ros) | |
| Bag name and storage location (bags are not committed) | |
| Recording length | |

## Results

Tool command and output (paste verbatim):

```
```

Plots (files in this folder):

-

Residuals and checks (e.g. residual RMS, axis spread, purity, correlation,
comparison with the previous calibration and with the warm/cold run):

-

## Resulting values

YAML lines copied into `config/sensor_calibration.yaml` or
`config/estimation.yaml`:

```yaml
```

## Notes

Anything unusual (bumps, gaps, temperature drift, repeated runs).
