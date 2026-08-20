from __future__ import annotations

import numpy as np

from beta_boom.numerics import muscl_rusanov_nonlinear_step


def test_muscl_step_preserves_constant_state() -> None:
    pressure = np.full(256, 3.25)
    updated, speed = muscl_rusanov_nonlinear_step(
        pressure,
        dtau=1.0e-4,
        dr=1.0,
        k_nl=2.0e-6,
    )
    assert np.array_equal(updated, pressure)
    assert speed == 6.5e-6


def test_muscl_step_is_finite_and_total_variation_bounded() -> None:
    pressure = np.zeros(512)
    pressure[180:330] = 5.0
    updated, _ = muscl_rusanov_nonlinear_step(
        pressure,
        dtau=1.0e-4,
        dr=0.5,
        k_nl=2.0e-6,
    )
    assert np.all(np.isfinite(updated))
    assert np.sum(np.abs(np.diff(updated))) <= np.sum(np.abs(np.diff(pressure))) + 1.0e-12
