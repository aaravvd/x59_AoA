from __future__ import annotations

import warnings

import numpy as np
import pytest

from beta_boom.pldb import (
    level_from_sones_nasa_2025,
    sones_from_level_nasa_2025,
    stevens_mark_vii_pldb_nasa_2025,
    stevens_mark_vii_pldb,
    third_octave_bands_nasa_2025,
    total_loudness_nasa_2025,
)


def test_legacy_metric_has_numpy_one_x_trapezoid_fallback(monkeypatch) -> None:
    monkeypatch.delattr(np, "trapezoid", raising=False)
    time = np.linspace(0.0, 0.1, 2048)
    pressure = 10.0 * np.sin(2.0 * np.pi * 100.0 * time)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        result = stevens_mark_vii_pldb(time, pressure)
    assert np.isfinite(result.pldb)


def test_exact_base10_bands_are_contiguous() -> None:
    centers, lower, upper = third_octave_bands_nasa_2025()
    assert centers.size == lower.size == upper.size == 43
    assert centers[0] == pytest.approx(1.2589254117941684)
    assert centers[29] == pytest.approx(1000.0)
    assert centers[-1] == pytest.approx(19952.623149688785)
    assert np.allclose(upper[:-1], lower[1:], rtol=1.0e-14, atol=1.0e-14)


def test_level_sone_equations_are_reciprocal() -> None:
    levels = np.array([-2.9, 0.0, 10.0, 31.9, 32.0, 50.0, 80.0])
    recovered = level_from_sones_nasa_2025(sones_from_level_nasa_2025(levels))
    assert np.allclose(recovered, levels, rtol=0.0, atol=1.0e-12)


def test_nasa_constant_loudness_example() -> None:
    pldb, total_sones, max_sones, factor = total_loudness_nasa_2025(np.full(41, 0.180))
    assert pldb == pytest.approx(30.472, abs=0.002)
    assert total_sones == pytest.approx(0.8894117647058823)
    assert max_sones == pytest.approx(0.180)
    assert factor == pytest.approx(0.0985294117647059)


def test_metric_uses_41_bands_and_explicit_correction() -> None:
    sample_rate = 64_000.0
    time = np.arange(int(0.20 * sample_rate)) / sample_rate
    pressure = np.sin(2.0 * np.pi * 1000.0 * time)
    base = stevens_mark_vii_pldb_nasa_2025(time, pressure, taper_duration_s=0.005)
    shifted = stevens_mark_vii_pldb_nasa_2025(
        time,
        pressure,
        taper_duration_s=0.005,
        event_correction_db=3.0,
    )
    assert base.band_centers_hz.size == 41
    assert base.fft_duration_s is not None and base.fft_duration_s > 2.0
    assert base.fft_length is not None and base.fft_length & (base.fft_length - 1) == 0
    energetic = base.band_spl_db > -250.0
    assert np.allclose(shifted.band_spl_db[energetic] - base.band_spl_db[energetic], 3.0)
    assert shifted.pldb > base.pldb


def test_metric_rejects_nonuniform_sampling() -> None:
    time = np.linspace(0.0, 0.1, 1000)
    time[500] += 1.0e-5
    with pytest.raises(ValueError, match="uniformly sampled"):
        stevens_mark_vii_pldb_nasa_2025(time, np.zeros_like(time))
