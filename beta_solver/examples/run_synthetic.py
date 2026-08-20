"""Create a synthetic near-field trace and exercise the public Beta API."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from beta_boom import (
    AuditedPropagationConfig,
    load_and_construct_source,
    propagate_audited_beta,
)


def main() -> None:
    output = Path("example_output").resolve()
    output.mkdir(parents=True, exist_ok=True)

    x_eq = np.linspace(-0.2, 1.7, 2401)
    front = 18.0 * np.tanh((x_eq - 0.10) / 0.006)
    rear = 13.0 * np.tanh((x_eq - 1.42) / 0.010)
    pressure = front - rear
    pressure -= np.linspace(pressure[0], pressure[-1], pressure.size)
    trace = pd.DataFrame(
        {
            "trial_target_absolute_angle_deg": 0.0,
            "time_s": 0.8,
            "R_over_L": 1.0,
            "x_equivalent_over_L": x_eq,
            "delta_p_Pa": pressure,
            "p_inf_Pa": 10520.0,
            "valid_sample": 1,
        }
    )
    trace_path = output / "synthetic_trace.csv"
    trace.to_csv(trace_path, index=False)

    tau, source_pressure, metadata, source = load_and_construct_source(
        trace_path,
        grid_points=2048,
    )
    config = AuditedPropagationConfig(
        aircraft_altitude_m=1500.0,
        range_steps=120,
        max_step_m=20.0,
        snapshot_count=6,
    )
    summary, waveform, snapshots, bands = propagate_audited_beta(
        tau,
        source_pressure,
        metadata,
        config,
    )
    source.to_csv(output / "source_waveform.csv", index=False)
    waveform.to_csv(output / "ground_waveform.csv", index=False)
    snapshots.to_csv(output / "range_snapshots.csv", index=False)
    bands.to_csv(output / "pldb_bands.csv", index=False)
    (output / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "NASA/TM-following incident result: "
        f"{summary['nasa_2025_incident']['pldb']:.3f} PLdB"
    )
    print(f"outputs: {output}")


if __name__ == "__main__":
    main()
