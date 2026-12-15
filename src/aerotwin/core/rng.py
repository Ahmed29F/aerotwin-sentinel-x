"""Deterministic, stream-isolated random number generation for reproducible runs."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

DEFAULT_STREAMS: tuple[str, ...] = (
    "physics",
    "imu",
    "baro",
    "gps",
    "mag",
    "faults",
    "ml",
)


class SeedBank:
    """Manage independent PCG64 streams derived from a single integer master seed."""

    def __init__(self, master_seed: int, streams: Iterable[str] = DEFAULT_STREAMS) -> None:
        if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0:
            raise ValueError(f"master_seed must be a non-negative integer, got {master_seed!r}")

        stream_names = tuple(sorted({name.strip() for name in streams if name.strip()}))
        if not stream_names:
            raise ValueError("SeedBank requires at least one non-empty stream name")

        self.master_seed: int = master_seed
        self._root_seq = np.random.SeedSequence(master_seed)
        child_sequences = self._root_seq.spawn(len(stream_names))

        # Each named stream receives an independent child SeedSequence so consuming samples
        # in one subsystem (e.g. faults) never shifts draws in another (e.g. physics).
        self._child_sequences: dict[str, np.random.SeedSequence] = dict(
            zip(stream_names, child_sequences, strict=True)
        )
        self._generators: dict[str, np.random.Generator] = {
            name: np.random.Generator(np.random.PCG64(seq))
            for name, seq in self._child_sequences.items()
        }

    @property
    def stream_names(self) -> tuple[str, ...]:
        """Return sorted tuple of registered stream names."""
        return tuple(self._generators.keys())

    def stream(self, name: str) -> np.random.Generator:
        """Return the dedicated Generator for the requested stream."""
        if name not in self._generators:
            raise KeyError(f"Unknown RNG stream {name!r}; registered: {self.stream_names}")
        return self._generators[name]

    def export_manifest(self) -> dict[str, int]:
        """Return master seed and deterministic 64-bit stream tags for provenance logging."""
        manifest: dict[str, int] = {"master_seed": self.master_seed}
        for name, seq in self._child_sequences.items():
            manifest[f"stream_{name}_tag"] = int(seq.generate_state(1, dtype=np.uint64)[0])
        return manifest
