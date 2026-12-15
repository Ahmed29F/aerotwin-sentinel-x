"""Determinism and stream-isolation tests for SeedBank."""

from __future__ import annotations

import numpy as np
import pytest

from aerotwin.core.rng import SeedBank


def test_seedbank_bit_exact_reproducibility() -> None:
    bank_a = SeedBank(master_seed=42)
    bank_b = SeedBank(master_seed=42)

    for stream_name in bank_a.stream_names:
        draws_a = bank_a.stream(stream_name).normal(size=256)
        draws_b = bank_b.stream(stream_name).normal(size=256)
        np.testing.assert_array_equal(draws_a, draws_b)

    assert bank_a.export_manifest() == bank_b.export_manifest()


def test_seedbank_stream_isolation() -> None:
    baseline = SeedBank(master_seed=99)
    perturbed = SeedBank(master_seed=99)

    # Heavy consumption in faults must not alter physics or imu streams.
    _ = perturbed.stream("faults").normal(size=5000)

    np.testing.assert_array_equal(
        baseline.stream("physics").normal(size=128),
        perturbed.stream("physics").normal(size=128),
    )
    np.testing.assert_array_equal(
        baseline.stream("imu").uniform(size=128),
        perturbed.stream("imu").uniform(size=128),
    )


def test_seedbank_validation_and_unknown_stream() -> None:
    bank = SeedBank(master_seed=0)
    with pytest.raises(KeyError):
        bank.stream("nonexistent")
    with pytest.raises(ValueError):
        SeedBank(master_seed=-1)
    with pytest.raises(ValueError):
        SeedBank(master_seed=True)
