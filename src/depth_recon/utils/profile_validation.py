"""Shared callback primitives for independent profile validation cohorts."""

from __future__ import annotations

from typing import Any

import torch

try:
    import pytorch_lightning as pl
except ImportError:  # pragma: no cover - for offline metric-only tooling

    class _Callback:
        """Minimal callback fallback for environments without Lightning."""

    class pl:  # type: ignore[no-redef]
        Callback = _Callback


class ProfileValidationCallback(pl.Callback):
    """Base callback for deterministic profile-cohort evaluation."""

    @staticmethod
    def _rank_indices(length: int) -> list[int]:
        """Shard explicit work items without distributed-sampler padding."""
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return list(range(length))
        return list(
            range(
                torch.distributed.get_rank(), length, torch.distributed.get_world_size()
            )
        )

    @staticmethod
    def _model_device(model: Any) -> torch.device:
        """Resolve the model parameter device, falling back for test doubles."""
        try:
            return next(model.parameters()).device
        except (AttributeError, StopIteration):
            return torch.device("cpu")
