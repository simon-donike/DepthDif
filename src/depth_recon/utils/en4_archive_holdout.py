"""Isolated validation against archive-screened EN4 profile holdouts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate

from depth_recon.utils.en4_candidate_validation import (
    CandidateProfileResult,
    _profile_figure,
)
from depth_recon.utils.normalizations import salinity_normalize, temperature_normalize
from depth_recon.utils.profile_validation import ProfileValidationCallback
from depth_recon.utils.reconstruction_validation import _evaluation_rng
from depth_recon.utils.validation_denoise import log_wandb_depth_errors
from depth_recon.utils.italian_validation import score_italian_predictions

AUDIT_STATUS = "no_spatiotemporal_candidate"
PREFIX = "val/en4_archive_holdout"
METRIC_DEPTH_BANDS_M = (
    0.0,
    10.0,
    50.0,
    100.0,
    200.0,
    500.0,
    700.0,
    2000.0,
    float("inf"),
)


class EN4ArchiveHoldoutValidation(ProfileValidationCallback):
    """Evaluate every eligible fixed EN4 holdout patch once per validation epoch."""

    def __init__(
        self,
        *,
        dataset: Any,
        candidate_df: pd.DataFrame,
        audit_path: str | Path,
        output_dir: str | Path,
        sample_count: int | None = None,
        batch_size: int | None = None,
        batch_size_per_rank: int | None = None,
        seed: int = 7,
        holdout_fraction: float = 0.2,
        min_input_profiles: int = 8,
        max_profiles_to_plot: int = 4,
        target_profile_ids: set[str] | None = None,
        metric_prefix: str = PREFIX,
        ddim_num_timesteps: int = 100,
        evaluation_sampler: str = "ddim",
        evaluation_steps: int | None = None,
    ) -> None:
        """Keep audit provenance and defer patch loading until real validation."""
        super().__init__()
        resolved_batch_size = (
            batch_size_per_rank
            if batch_size_per_rank is not None
            else (4 if batch_size is None else batch_size)
        )
        if batch_size is not None and batch_size_per_rank is not None:
            if int(batch_size) != int(batch_size_per_rank):
                raise ValueError("batch_size and batch_size_per_rank disagree.")
        if (
            (sample_count is not None and sample_count < 1)
            or resolved_batch_size < 1
            or min_input_profiles < 0
            or seed < 0
        ):
            raise ValueError(
                "Holdout sample_count (when set) and batch_size_per_rank must be positive; "
                "min_input_profiles must be nonnegative and seed must be "
                "nonnegative."
            )
        if not 0 < holdout_fraction < 1 or max_profiles_to_plot < 0:
            raise ValueError(
                "Holdout fraction must be in (0, 1), and plot count nonnegative."
            )
        if candidate_df.attrs.get("audit_status_filter") != AUDIT_STATUS:
            raise ValueError(
                "Archive holdouts require the historical no-candidate audit filter."
            )
        if not candidate_df.attrs.get("quality_filter_enabled"):
            raise ValueError("Archive holdouts require QC-filtered profiles.")
        if candidate_df.empty:
            raise ValueError("No historical archive candidates survive the selection.")
        if getattr(dataset, "heldout_argo_location_keys", set()):
            raise ValueError(
                "Archive holdouts require an unmodified validation dataset."
            )
        self.dataset = dataset
        self.candidates = candidate_df.drop_duplicates(
            ["profile_source_file", "source_profile_idx"]
        ).reset_index(drop=True)
        self.audit_path = Path(audit_path)
        with self.audit_path.open("rb") as stream:
            self.audit_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        self.output_dir = Path(output_dir)
        self.sample_count = None if sample_count is None else int(sample_count)
        self.batch_size_per_rank = int(resolved_batch_size)
        self.batch_size = self.batch_size_per_rank  # compatibility for old callers
        self.seed = int(seed)
        self.holdout_fraction = float(holdout_fraction)
        self.min_input_profiles = int(min_input_profiles)
        self.max_profiles_to_plot = int(max_profiles_to_plot)
        self.target_profile_ids = (
            None if target_profile_ids is None else frozenset(target_profile_ids)
        )
        self.metric_prefix = str(metric_prefix).rstrip("/")
        if int(ddim_num_timesteps) < 1:
            raise ValueError("ddim_num_timesteps must be positive.")
        self.ddim_num_timesteps = int(ddim_num_timesteps)
        self.evaluation_sampler = str(evaluation_sampler).strip().lower()
        if self.evaluation_sampler not in {"ddim", "ddpm"}:
            raise ValueError("EN4 evaluation_sampler must be 'ddim' or 'ddpm'.")
        self.evaluation_steps = int(
            evaluation_steps
            if evaluation_steps is not None
            else (self.ddim_num_timesteps if self.evaluation_sampler == "ddim" else 1000)
        )
        if self.evaluation_steps < 1:
            raise ValueError("EN4 evaluation_steps must be positive.")
        self.patch_indices: list[int] = []
        self.holdouts: set[tuple[int, int, int]] = set()
        self.assignments = pd.DataFrame()
        self.references: dict[str, np.ndarray] = {}
        self.depth_axis_m = np.asarray(dataset.argo_store.depth_axis_m)
        self._last_epoch: int | None = None
        self.selection: dict[str, Any] = {}

    def state_dict(self) -> dict[str, Any]:
        """Preserve once-per-epoch cadence when resuming mid-epoch."""
        return {"last_epoch": self._last_epoch}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the last successfully evaluated epoch."""
        self._last_epoch = state_dict.get("last_epoch")

    def _select_patches(self, fields: tuple[str, ...]) -> None:
        """Draw patches across dates, preserving input support under global holdouts."""
        if self.target_profile_ids is not None:
            self._select_fixed_profiles(fields)
            return
        rng = np.random.default_rng(self.seed)
        rows = self.dataset._rows.reset_index(drop=True)
        usable = np.zeros(len(self.candidates), dtype=bool)
        for field in fields:
            usable |= self.candidates[f"{field}_valid_depth_count"].to_numpy() > 0
        candidates = self.candidates.loc[usable]
        by_date = {int(date): group for date, group in candidates.groupby("date")}
        dates = rng.permutation(sorted(set(rows["date"]) & set(by_date))).tolist()
        pools = {
            date: iter(rng.permutation(rows.index[rows["date"].eq(date)]).tolist())
            for date in dates
        }
        observed_by_patch: dict[int, set[tuple[int, int, int]]] = {}
        assignments = []
        tile = int(self.dataset.tile_size)
        while dates and (
            self.sample_count is None or len(self.patch_indices) < self.sample_count
        ):
            for date in list(dates):
                # Select at most one eligible patch per date per round, so a
                # dense cruise cannot consume the entire annual patch budget.
                for index in pools[date]:
                    row = rows.iloc[index]
                    y0, x0 = int(row.grid_y0), int(row.grid_x0)
                    covered = by_date[date].loc[
                        by_date[date]["grid_row"].between(y0, y0 + tile - 1)
                        & by_date[date]["grid_col"].between(x0, x0 + tile - 1)
                    ]
                    if covered.empty:
                        continue
                    sample = self.dataset[index]
                    observed_mask = torch.zeros((tile, tile), dtype=torch.bool)
                    for field in fields:
                        key = (
                            "x_salinity_valid_mask"
                            if field == "salinity"
                            else "x_valid_mask"
                        )
                        observed_mask |= sample[key].bool().any(dim=0)
                    observed = {
                        (date, y0 + int(y), x0 + int(x))
                        for y, x in torch.nonzero(observed_mask).tolist()
                    }
                    locations = sorted(
                        {
                            (date, int(item.grid_row), int(item.grid_col))
                            for item in covered.itertuples(index=False)
                        }
                        & observed - self.holdouts
                    )
                    available = len(observed - self.holdouts) - self.min_input_profiles
                    count = min(
                        max(1, round(len(locations) * self.holdout_fraction)), available
                    )
                    if not locations or count < 1:
                        continue
                    new_holdouts = {
                        locations[position]
                        for position in rng.choice(
                            len(locations), size=count, replace=False
                        )
                    }
                    target_assignments = [
                        item
                        for item in covered.to_dict(orient="records")
                        if (
                            date,
                            int(item["grid_row"]),
                            int(item["grid_col"]),
                        )
                        in new_holdouts
                    ]
                    # A zero input minimum is valid, but every evaluated patch
                    # must still contribute at least one held-out target profile.
                    if not target_assignments:
                        continue
                    proposed = self.holdouts | new_holdouts
                    if any(
                        len(support - proposed) < self.min_input_profiles
                        for support in observed_by_patch.values()
                    ):
                        continue
                    self.patch_indices.append(int(index))
                    observed_by_patch[index] = observed
                    self.holdouts = proposed
                    assignments.extend(
                        {
                            **item,
                            "patch_index": int(index),
                            "local_row": int(item["grid_row"]) - y0,
                            "local_col": int(item["grid_col"]) - x0,
                        }
                        for item in target_assignments
                    )
                    break
                else:
                    dates.remove(date)
                if (
                    self.sample_count is not None
                    and len(self.patch_indices) >= self.sample_count
                ):
                    break
        if not assignments:
            raise ValueError(
                "No archive-holdout patches retain an eligible target profile and "
                "the configured minimum input locations."
            )
        self.assignments = pd.DataFrame.from_records(assignments)
        indices = self.assignments["profile_index"].to_numpy(dtype=np.int64)
        store = self.dataset.argo_store
        for field in fields:
            values = getattr(store, f"load_{field}_profiles")(indices)
            # Enforce the same QC policy even when the training store is permissive.
            quality = store._quality_mask_for_variable(
                "psal" if field == "salinity" else "temp", indices=indices
            )
            self.references[field] = np.where(quality, values, np.nan)
        self.selection = {
            "audit_path": str(self.audit_path.resolve()),
            "audit_sha256": self.audit_sha256,
            "audit_status": AUDIT_STATUS,
            "evidence": "No candidate in the supplied historical archive within 24 hours / 25 km; not confirmed non-assimilation.",
            "validation_year": self.candidates.attrs.get("validation_year"),
            "quality_filter_enabled": True,
            "accepted_qc_flags": list(store.accepted_qc_flags),
            "output_fields": list(fields),
            "seed": self.seed,
            "holdout_fraction": self.holdout_fraction,
            "requested_patch_count": self.sample_count,
            "selected_patch_count": len(self.patch_indices),
            "batch_size_per_rank": self.batch_size_per_rank,
            "evaluation_sampler": self.evaluation_sampler,
            "evaluation_steps": self.evaluation_steps,
            "min_input_locations": self.min_input_profiles,
            "retained_input_locations_min": min(
                len(v - self.holdouts) for v in observed_by_patch.values()
            ),
            "depth_axis_m": self.depth_axis_m.tolist(),
            "patches": [
                {
                    "index": i,
                    **rows.loc[i, ["date", "grid_y0", "grid_x0"]].astype(int).to_dict(),
                }
                for i in self.patch_indices
            ],
            "heldout_locations": [list(key) for key in sorted(self.holdouts)],
            "profiles": self.assignments.to_dict(orient="records"),
        }

    def _select_fixed_profiles(self, fields: tuple[str, ...]) -> None:
        """Assign every frozen target profile to one patch without resampling."""
        required = {"profile_source_file", "source_profile_idx"}
        if not required.issubset(self.candidates.columns):
            raise ValueError("Frozen EN4 targets require source profile identities.")
        rows = self.dataset._rows.reset_index(drop=True)
        candidates = self.candidates.copy()
        candidates["profile_key"] = list(
            zip(
                candidates["profile_source_file"].astype(str),
                candidates["source_profile_idx"].astype(int),
            )
        )
        candidates = candidates.loc[
            candidates["profile_key"].map(
                lambda key: f"{key[0]}:{key[1]}" in self.target_profile_ids
            )
        ]
        found = set(candidates["profile_key"].map(lambda key: f"{key[0]}:{key[1]}"))
        missing = self.target_profile_ids - found
        if missing:
            raise ValueError(
                f"{len(missing)} frozen EN4 targets are not eligible in the "
                "configured profile store."
            )

        rng = np.random.default_rng(self.seed)
        tile = int(self.dataset.tile_size)
        pending = set(
            zip(
                candidates["date"].astype(int),
                candidates["grid_row"].astype(int),
                candidates["grid_col"].astype(int),
            )
        )
        assignments: list[dict[str, Any]] = []
        observed_by_patch: dict[int, set[tuple[int, int, int]]] = {}
        date_values = sorted(set(rows["date"]) & set(candidates["date"]))
        for date in rng.permutation(date_values):
            patch_pool = rng.permutation(
                rows.index[rows["date"].eq(date)].to_numpy()
            ).tolist()
            for index in patch_pool:
                row = rows.iloc[index]
                y0, x0 = int(row.grid_y0), int(row.grid_x0)
                covered = candidates.loc[
                    candidates["date"].eq(date)
                    & candidates["grid_row"].between(y0, y0 + tile - 1)
                    & candidates["grid_col"].between(x0, x0 + tile - 1)
                ]
                locations = [
                    (
                        int(item.date),
                        int(item.grid_row),
                        int(item.grid_col),
                    )
                    for item in covered.itertuples(index=False)
                    if (
                        int(item.date),
                        int(item.grid_row),
                        int(item.grid_col),
                    )
                    in pending
                ]
                if not locations:
                    continue
                sample = self.dataset[int(index)]
                observed_mask = torch.zeros((tile, tile), dtype=torch.bool)
                for field in fields:
                    key = "x_salinity_valid_mask" if field == "salinity" else "x_valid_mask"
                    observed_mask |= sample[key].bool().any(dim=0)
                observed = {
                    (int(date), y0 + int(y), x0 + int(x))
                    for y, x in torch.nonzero(observed_mask).tolist()
                }
                target_locations = set(locations)
                if len(observed - (self.holdouts | target_locations)) < self.min_input_profiles:
                    continue
                self.patch_indices.append(int(index))
                observed_by_patch[int(index)] = observed
                self.holdouts.update(target_locations)
                pending.difference_update(target_locations)
                for item in covered.to_dict(orient="records"):
                    location = (
                        int(item["date"]),
                        int(item["grid_row"]),
                        int(item["grid_col"]),
                    )
                    if location in target_locations:
                        assignments.append(
                            {
                                **item,
                                "patch_index": int(index),
                                "local_row": location[1] - y0,
                                "local_col": location[2] - x0,
                            }
                        )
            if not pending:
                break
        if pending:
            raise ValueError(
                f"{len(pending)} frozen EN4 target locations are not covered by "
                "eligible validation patches."
            )
        self.assignments = pd.DataFrame.from_records(assignments)
        indices = self.assignments["profile_index"].to_numpy(dtype=np.int64)
        store = self.dataset.argo_store
        for field in fields:
            values = getattr(store, f"load_{field}_profiles")(indices)
            quality = store._quality_mask_for_variable(
                "psal" if field == "salinity" else "temp", indices=indices
            )
            self.references[field] = np.where(quality, values, np.nan)
        self.selection = {
            "selection_mode": "frozen_profile_ids",
            "target_profile_count": len(self.assignments),
            "target_location_count": len(self.holdouts),
            "target_profile_ids": sorted(self.target_profile_ids),
            "selected_patch_count": len(self.patch_indices),
            "batch_size_per_rank": self.batch_size_per_rank,
            "min_input_locations": self.min_input_profiles,
            "retained_input_locations_min": min(
                len(observed - self.holdouts) for observed in observed_by_patch.values()
            ),
            "patches": [
                {
                    "index": index,
                    **rows.loc[index, ["date", "grid_y0", "grid_x0"]]
                    .astype(int)
                    .to_dict(),
                }
                for index in self.patch_indices
            ],
            "profiles": self.assignments.to_dict(orient="records"),
        }

    def _masked_sample(self, index: int) -> dict[str, Any]:
        """Mask all fields and depths on tensor copies, including overlapping patches."""
        sample = dict(self.dataset[index])
        row = self.dataset._rows.iloc[index]
        for key in ("x", "x_salinity"):
            if key not in sample:
                continue
            values = sample[key].clone()
            mask = sample[f"{key}_valid_mask"].clone()
            for date, y, x in self.holdouts:
                local_y, local_x = y - int(row.grid_y0), x - int(row.grid_x0)
                if (
                    date == int(row.date)
                    and 0 <= local_y < values.shape[-2]
                    and 0 <= local_x < values.shape[-1]
                ):
                    values[:, local_y, local_x] = 0
                    mask[:, local_y, local_x] = False
            sample[key] = values
            sample[f"{key}_valid_mask"] = mask
            if f"{key}_valid_mask_1d" in sample:
                sample[f"{key}_valid_mask_1d"] = mask.bool().any(dim=0, keepdim=True)
        return sample

    @staticmethod
    def _statistics(
        predicted: np.ndarray, glorys: np.ndarray, observed: np.ndarray
    ) -> np.ndarray:
        """Pool paired errors without dropping failed predictions from scored support."""
        support = np.isfinite(observed) & np.isfinite(glorys)
        output = []
        for values in (predicted, glorys):
            with np.errstate(invalid="ignore"):
                error = np.where(
                    np.isfinite(values), values.astype(np.float64) - observed, np.inf
                )
            error = np.where(support, error, 0.0)
            output.append(
                np.stack(
                    (
                        np.square(error).sum(0),
                        np.abs(error).sum(0),
                        support.sum(0),
                        np.where(support, error, 0.0).sum(0),
                    )
                )
            )
        return np.stack(output)

    def _consume_batch(
        self,
        batch,
        prediction,
        indices,
        fields,
        statistics,
        counts,
        examples,
        metric_rows,
        signed_statistics,
    ):
        """Match predictions to immutable patch indices and accumulate raw-profile errors."""
        for local_index, index in enumerate(indices):
            assigned = self.assignments.loc[self.assignments["patch_index"].eq(index)]
            for field in fields:
                normalize = (
                    salinity_normalize if field == "salinity" else temperature_normalize
                )
                key = "y_salinity" if field == "salinity" else "y"
                glorys_key = f"{key}_glorys" if f"{key}_glorys" in batch else key
                glorys = normalize(
                    mode="denorm", tensor=batch[glorys_key][local_index].float()
                )
                domain = batch[f"{glorys_key}_valid_mask"][local_index].bool()
                if "land_mask" in batch:
                    domain = domain & batch["land_mask"][local_index].bool()
                glorys = glorys.masked_fill(~domain, float("nan"))
                predicted = prediction.get(f"y_hat_{field}_denorm")
                if predicted is None and len(fields) == 1:
                    predicted = prediction.get("y_hat_denorm")
                if (
                    not torch.is_tensor(predicted)
                    or predicted[local_index].shape != glorys.shape
                ):
                    raise ValueError(
                        f"Missing or mismatched {field} holdout prediction."
                    )
                yy = assigned["local_row"].to_numpy()
                xx = assigned["local_col"].to_numpy()
                pred_values = (
                    predicted[local_index, :, yy, xx].T.detach().float().cpu().numpy()
                )
                glorys_values = glorys[:, yy, xx].T.detach().float().cpu().numpy()
                observed = self.references[field][assigned.index.to_numpy()]
                corrected = normalize(
                    mode="denorm", tensor=batch[key][local_index].float()
                )[:, yy, xx].T.detach().float().cpu().numpy()
                corrected_domain = batch[f"{key}_valid_mask"][
                    local_index
                ].bool().clone()
                if "land_mask" in batch:
                    corrected_domain &= batch["land_mask"][local_index].bool()
                corrected_domain = (
                    corrected_domain[:, yy, xx].T.detach().cpu().numpy().astype(bool)
                )
                corrected = np.where(corrected_domain, corrected, np.nan)
                climatology_key = (
                    "climatology_salinity" if field == "salinity" else "climatology"
                )
                if climatology_key not in batch:
                    raise ValueError(
                        f"EN4 archive validation requires {climatology_key!r} "
                        "to match Italian validation baselines."
                    )
                climatology = normalize(
                    mode="denorm",
                    tensor=batch[climatology_key][local_index].float(),
                )[:, yy, xx].T.detach().float().cpu().numpy()
                for position, (_, item) in enumerate(assigned.iterrows()):
                    baseline_support = (
                        np.isfinite(observed[position])
                        & np.isfinite(glorys_values[position])
                        & np.isfinite(corrected[position])
                        & np.isfinite(climatology[position])
                    )
                    for depth_index in np.flatnonzero(baseline_support):
                        metric_rows[field].append(
                            {
                                "profile_id": (
                                    f"{item.profile_source_file}:"
                                    f"{int(item.source_profile_idx)}"
                                ),
                                "depth_m": float(self.depth_axis_m[depth_index]),
                                "observation": float(observed[position, depth_index]),
                                "model": float(pred_values[position, depth_index]),
                                "raw_glorys": float(glorys_values[position, depth_index]),
                                "corrected_glorys": float(
                                    corrected[position, depth_index]
                                ),
                                "climatology": float(climatology[position, depth_index]),
                            }
                        )
                stats = self._statistics(pred_values, glorys_values, observed)
                statistics[field] += torch.as_tensor(
                    stats[:, :3], device=statistics[field].device
                )
                signed_statistics[field] += torch.as_tensor(
                    stats[:, 3], device=signed_statistics[field].device
                )
                supported = (np.isfinite(observed) & np.isfinite(glorys_values)).any(
                    axis=1
                )
                counts[field][0] += int(supported.sum())
                counts[field][1] += len(
                    assigned.loc[
                        supported, ["date", "grid_row", "grid_col"]
                    ].drop_duplicates()
                )
                for position, (profile_index, item) in enumerate(assigned.iterrows()):
                    if (
                        not supported[position]
                        or len(examples[field]) >= self.max_profiles_to_plot
                    ):
                        continue
                    result = CandidateProfileResult(
                        variable=field,
                        date=int(item.date),
                        latitude=float(item.lat),
                        longitude=float(item.lon),
                        profile_source_file=str(item.profile_source_file),
                        source_profile_idx=int(item.source_profile_idx),
                        prediction=pred_values[position],
                        glorys=glorys_values[position],
                        en4=observed[position],
                    )
                    examples[field].append((int(profile_index), result))

    def _log_figures(self, trainer, statistics, examples):
        """Log error curves, bounded profile examples and selection provenance on rank zero."""
        logger = trainer.logger
        experiment = getattr(logger, "experiment", None)
        if experiment is None or not hasattr(experiment, "log"):
            return
        import wandb

        for field, stats in statistics.items():
            unit = "PSU" if field == "salinity" else "deg C"
            log_wandb_depth_errors(
                logger=logger,
                statistics=dict(zip(("Prediction", "GLORYS"), stats)),
                depth_axis_m=self.depth_axis_m,
                prefix=self.metric_prefix,
                image_key=f"{field}_absolute_error_by_depth",
                error_label=f"Mean absolute error vs held-out EN4 ({unit})",
                title=f"Held-out EN4 — no historical archive candidate: {field}",
            )
            selected = sorted(examples[field], key=lambda item: item[0])[
                : self.max_profiles_to_plot
            ]
            if selected:
                figure = _profile_figure(
                    [item[1] for item in selected],
                    depth_axis_m=self.depth_axis_m,
                    max_profiles=self.max_profiles_to_plot,
                )
                try:
                    figure.suptitle(
                        f"Held-out EN4 — no historical archive candidate: {field}"
                    )
                    experiment.log(
                        {f"{self.metric_prefix}/{field}_profiles": wandb.Image(figure)}
                    )
                finally:
                    plt.close(figure)
        columns = [
            "date",
            "lat",
            "lon",
            "profile_source_file",
            "source_profile_idx",
            "patch_index",
        ]
        experiment.log(
            {
                f"{self.metric_prefix}/selection": wandb.Table(
                    columns=columns, data=self.assignments[columns].values.tolist()
                ),
                f"{self.metric_prefix}/audit_sha256": self.audit_sha256,
                f"{self.metric_prefix}/audit_status": AUDIT_STATUS,
                f"{self.metric_prefix}/seed": self.seed,
            }
        )

    def _record_selection(self, trainer) -> None:
        """Check identical rank selections and preserve the original run manifest."""
        content = json.dumps(self.selection, indent=2, sort_keys=True) + "\n"
        distributed = (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        )
        if distributed:
            digests = [None] * trainer.world_size
            torch.distributed.all_gather_object(
                digests, hashlib.sha256(content.encode()).hexdigest()
            )
            if len(set(digests)) != 1:
                raise ValueError("EN4 holdout selection differs between ranks.")
        error = [None]
        if trainer.is_global_zero:
            try:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                selection_name = (
                    "en4_archive_test_selection.json"
                    if self.metric_prefix.startswith("test/")
                    else "en4_archive_holdout_selection.json"
                )
                path = self.output_dir / selection_name
                if path.exists() and path.read_text() != content:
                    raise ValueError(
                        "Existing EN4 holdout selection differs; use a new run directory."
                    )
                path.write_text(content)
            except (OSError, ValueError) as exc:
                error[0] = str(exc)
        # A rank-zero provenance failure must reach peers before they enter metric reductions.
        if distributed:
            torch.distributed.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise ValueError(error[0])

    @torch.no_grad()
    def on_validation_epoch_end(self, trainer, pl_module):
        """Reconstruct all selected patches once per epoch with active raw/EMA weights."""
        epoch = int(trainer.current_epoch)
        if trainer.sanity_checking or self._last_epoch == epoch:
            return
        fields = tuple(getattr(pl_module, "output_fields", ("temperature",)))
        if not self.patch_indices:
            with _evaluation_rng(pl_module.device, self.seed):
                self._select_patches(fields)
            self._record_selection(trainer)
        statistics = {
            field: torch.zeros(
                (2, 3, len(self.depth_axis_m)),
                dtype=torch.float64,
                device=pl_module.device,
            )
            for field in fields
        }
        signed_statistics = {
            field: torch.zeros(
                (2, len(self.depth_axis_m)),
                dtype=torch.float64,
                device=pl_module.device,
            )
            for field in fields
        }
        counts = {
            field: torch.zeros(2, dtype=torch.float64, device=pl_module.device)
            for field in fields
        }
        examples = {field: [] for field in fields}
        metric_rows = {field: [] for field in fields}
        previous_sampler = getattr(pl_module, "val_sampler", None)
        previous_sampler_name = getattr(pl_module, "val_inference_sampler", None)
        previous_ddim_steps = getattr(pl_module, "val_ddim_num_timesteps", None)
        installed_evaluation_sampler = False
        if (
            callable(getattr(pl_module, "_build_validation_sampler", None))
            and hasattr(pl_module, "val_ddim_num_timesteps")
            and hasattr(getattr(pl_module, "model", None), "forward_process")
        ):
            pl_module.val_inference_sampler = self.evaluation_sampler
            if self.evaluation_sampler == "ddim":
                pl_module.val_ddim_num_timesteps = self.evaluation_steps
                pl_module.val_sampler = pl_module._build_validation_sampler(
                    pl_module.model.forward_process.betas
                )
            else:
                configured_sampler = getattr(
                    getattr(pl_module, "model", None), "sampler", None
                )
                configured_steps = getattr(configured_sampler, "num_timesteps", None)
                if (
                    configured_steps is not None
                    and int(configured_steps) != self.evaluation_steps
                ):
                    raise ValueError(
                        "EN4 test DDPM step count does not match the model sampler."
                    )
                pl_module.val_sampler = None
            installed_evaluation_sampler = True
        try:
            for batch_index, offset in enumerate(
                range(0, len(self.patch_indices), self.batch_size_per_rank)
            ):
                # Explicit global batch indices prevent DDP sampler padding or mismatched profiles.
                if batch_index % trainer.world_size != trainer.global_rank:
                    continue
                indices = self.patch_indices[
                    offset : offset + self.batch_size_per_rank
                ]
                with _evaluation_rng(pl_module.device, self.seed + batch_index):
                    batch = default_collate([self._masked_sample(i) for i in indices])
                    batch = pl_module.transfer_batch_to_device(
                        batch, pl_module.device, 0
                    )
                    batch["return_intermediates"] = False
                    with trainer.precision_plugin.forward_context():
                        prediction = pl_module.predict_step(batch, batch_idx=batch_index)
                    self._consume_batch(
                        batch,
                        prediction,
                        indices,
                        fields,
                        statistics,
                        counts,
                        examples,
                        metric_rows,
                        signed_statistics,
                    )
                    del prediction, batch
        finally:
            if installed_evaluation_sampler:
                pl_module.val_sampler = previous_sampler
                pl_module.val_inference_sampler = previous_sampler_name
                if previous_ddim_steps is not None:
                    pl_module.val_ddim_num_timesteps = previous_ddim_steps
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered_rows = [None] * trainer.world_size
            torch.distributed.all_gather_object(gathered_rows, metric_rows)
            metric_rows = {
                field: [
                    row
                    for rank_rows in gathered_rows
                    for row in rank_rows[field]
                ]
                for field in fields
            }
        metrics = {
            f"{self.metric_prefix}/patch_count": float(len(self.patch_indices)),
            f"{self.metric_prefix}/selected_profile_count": float(len(self.assignments)),
            f"{self.metric_prefix}/selected_location_count": float(len(self.holdouts)),
            f"{self.metric_prefix}/date_count": float(self.assignments["date"].nunique()),
            f"{self.metric_prefix}/ema_weights": float(
                any(
                    bool(getattr(callback, "weights_are_applied", False))
                    for callback in getattr(trainer, "callbacks", [])
                )
            ),
        }
        for field in fields:
            statistics[field] = trainer.strategy.reduce(
                statistics[field], reduce_op="sum"
            )
            signed_statistics[field] = trainer.strategy.reduce(
                signed_statistics[field], reduce_op="sum"
            )
            counts[field] = trainer.strategy.reduce(counts[field], reduce_op="sum")
            depth_axis = np.asarray(self.depth_axis_m, dtype=float)
            for method_index, (label, stats) in enumerate(
                zip(("prediction", "glorys"), statistics[field])
            ):
                squared, absolute, count = stats
                supported = count > 0
                prefix = f"{self.metric_prefix}/{field}_{label}"
                metrics[f"{prefix}_mae"] = (
                    absolute.sum() / count.sum().clamp_min(1)
                    if supported.any()
                    else torch.tensor(float("nan"), device=stats.device)
                )
                metrics[f"{prefix}_rmse"] = (
                    torch.sqrt(squared.sum() / count.sum().clamp_min(1))
                    if supported.any()
                    else torch.tensor(float("nan"), device=stats.device)
                )
                metrics[f"{prefix}_equal_depth_mae"] = (
                    absolute[supported] / count[supported]
                ).mean()
                metrics[f"{prefix}_equal_depth_rmse"] = torch.sqrt(
                    squared[supported] / count[supported]
                ).mean()
                # Match Italian validation's pooled overall and canonical depth-band
                # MAE/RMSE/bias/count metrics while retaining legacy flat keys.
                for group, selected in (
                    ("overall", torch.ones_like(count, dtype=torch.bool)),
                    *(
                        (
                            f"{lower:g}_{upper:g}",
                            torch.as_tensor(
                                (depth_axis >= lower) & (depth_axis < upper),
                                dtype=torch.bool,
                                device=count.device,
                            ),
                        )
                        for lower, upper in zip(
                            METRIC_DEPTH_BANDS_M[:-1], METRIC_DEPTH_BANDS_M[1:]
                        )
                    ),
                ):
                    group_count = count[selected].sum()
                    group_squared = squared[selected].sum()
                    group_absolute = absolute[selected].sum()
                    group_signed = signed_statistics[field][
                        method_index, selected
                    ].sum()
                    metric_method = "model" if label == "prediction" else label
                    group_prefix = f"{self.metric_prefix}/{field}_{metric_method}/{group}"
                    metrics[f"{group_prefix}/mae"] = (
                        group_absolute / group_count.clamp_min(1)
                    )
                    metrics[f"{group_prefix}/rmse"] = torch.sqrt(
                        group_squared / group_count.clamp_min(1)
                    )
                    metrics[f"{group_prefix}/bias"] = (
                        group_signed / group_count.clamp_min(1)
                    )
                    metrics[f"{group_prefix}/count"] = group_count
            reference_rmse = metrics[f"{self.metric_prefix}/{field}_glorys_rmse"]
            metrics[f"{self.metric_prefix}/{field}_skill_vs_glorys"] = (
                1 - metrics[f"{self.metric_prefix}/{field}_prediction_rmse"] / reference_rmse
                if reference_rmse > 0
                else torch.tensor(float("nan"), device=pl_module.device)
            )
            metrics[f"{self.metric_prefix}/{field}_valid_values"] = statistics[field][0, 2].sum()
            metrics[f"{self.metric_prefix}/{field}_validated_profile_count"] = counts[field][0]
            metrics[f"{self.metric_prefix}/{field}_validated_location_count"] = counts[field][1]
            frame = pd.DataFrame(
                metric_rows[field],
                columns=[
                    "profile_id",
                    "depth_m",
                    "observation",
                    "model",
                    "raw_glorys",
                    "corrected_glorys",
                    "climatology",
                ],
            )
            if not frame.empty:
                scores = score_italian_predictions(
                    frame,
                    prediction_columns=(
                        "model",
                        "raw_glorys",
                        "corrected_glorys",
                        "climatology",
                    ),
                    bands_m=METRIC_DEPTH_BANDS_M,
                )
                for method, groups in scores.items():
                    for group, values in groups.items():
                        for metric, value in values.items():
                            metrics[
                                f"{self.metric_prefix}/{field}_{method}/{group}/{metric}"
                            ] = float(value)
        if self.metric_prefix.startswith("test/"):
            if trainer.is_global_zero and getattr(trainer, "logger", None) is not None:
                trainer.logger.log_metrics(
                    {
                        key: float(value.detach().cpu())
                        if torch.is_tensor(value)
                        else float(value)
                        for key, value in metrics.items()
                    },
                    step=getattr(trainer, "global_step", None),
                )
        else:
            pl_module.log_dict(
                metrics, on_step=False, on_epoch=True, sync_dist=False, batch_size=1
            )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            # Only bounded examples cross ranks; dense reconstructions are discarded per batch.
            gathered = [None] * trainer.world_size
            torch.distributed.all_gather_object(gathered, examples)
            examples = {
                field: [
                    item for rank_examples in gathered for item in rank_examples[field]
                ]
                for field in fields
            }
        if trainer.is_global_zero:
            self._log_figures(trainer, statistics, examples)
        self._last_epoch = epoch


class EN4ArchiveTestValidation(EN4ArchiveHoldoutValidation):
    """Run the independent frozen EN4 test cohort in Lightning's test stage."""

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        """Do not leak test metrics into recurring validation epochs."""

    def state_dict(self) -> dict[str, Any]:
        """Do not persist one-off test completion into resumable checkpoints."""
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Allow the configured test cohort to run for every explicit evaluation."""
        self._last_epoch = None

    def _evaluate_with_configured_weights(self, trainer, pl_module) -> None:
        """Use EMA test weights when the configured callback has initialized them."""
        ema = next(
            (
                callback
                for callback in getattr(trainer, "callbacks", ())
                if callback.__class__.__name__ == "EMA"
                and bool(getattr(callback, "evaluate_ema_weights_instead", False))
                and bool(getattr(callback, "ema_initialized", False))
            ),
            None,
        )
        installed = ema is not None and not bool(
            getattr(ema, "weights_are_applied", False)
        )
        if installed:
            ema.apply_ema(pl_module)
        try:
            EN4ArchiveHoldoutValidation.on_validation_epoch_end(
                self, trainer, pl_module
            )
        finally:
            if installed:
                ema.restore_original_weights(pl_module)

    def on_test_epoch_end(self, trainer, pl_module) -> None:
        """Evaluate only the frozen test cohort after the test driver batch."""
        self._evaluate_with_configured_weights(trainer, pl_module)
