"""Train the main diffusion model from YAML configs.

This script builds the dataset/datamodule, instantiates the configured pixel-space
or latent diffusion model, restores checkpoints when requested, and launches the
PyTorch Lightning training run.

Typical CLI:
    /work/envs/depth/bin/python train.py --scenario temperature
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any
import warnings

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import WandbLogger

if __package__ in {None, ""}:
    # Keep the root-level training script runnable from a fresh src-layout checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from depth_recon.data.datamodule import DepthTileDataModule
from depth_recon.data.dataset_argo_geotiff_gridded import ArgoGeoTIFFGriddedPatchDataset
from depth_recon.data.preflight_climatology import prepare_training_climatology
from depth_recon.inference.core import load_checkpoint_weights
from depth_recon.inference.export_paper_metrics import (
    EN4_CANDIDATE_AUDIT_STATUS,
    load_en4_candidate_profiles,
    load_dataset_context,
)
from depth_recon.models.baselines import (
    IDWInterpolationBaseline,
    PointwiseLSTMBaseline,
    ProfileCNNInfillingBaseline,
    UNet2DInfillingBaseline,
    UNetInfillingBaseline,
)
from depth_recon.models.diffusion import EMA, PixelDiffusionConditional
from depth_recon.models.latent import LatentDiffusionConditional
from depth_recon.utils.en4_candidate_validation import EN4CandidateValidationCallback
from depth_recon.utils.en4_archive_holdout import (
    AUDIT_STATUS,
    EN4ArchiveHoldoutValidation,
    EN4ArchiveTestValidation,
)
from depth_recon.utils.hard_region_validation import HardRegionValidationCallback
from depth_recon.utils.italian_validation import build_italian_validation_callback
from depth_recon.utils.reconstruction_validation import FullReconstructionValidation
from depth_recon.configs.config_resolver_pixel import (
    DEFAULT_PIXEL_TRAINING_CONFIG_PATH,
    FULL_RECONSTRUCTION_MONITOR,
    PIXEL_SCENARIOS,
    load_pixel_training_config,
)

PIXEL_TRAINING_CONFIG_PATH = DEFAULT_PIXEL_TRAINING_CONFIG_PATH


def load_frozen_en4_profile_split(path: Path) -> dict[str, Any]:
    """Load a checked-in, optionally gzip-compressed frozen EN4 cohort manifest."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def load_frozen_en4_target_ids(
    *,
    config: Mapping[str, Any],
    stage: str,
    validation_year: int,
    candidate_path: Path,
) -> set[str]:
    """Load one stage's target identities from the configured frozen split manifest."""
    manifest_value = config.get("profile_split_path")
    if not manifest_value:
        raise ValueError("EN4 archive holdout requires profile_split_path.")
    manifest_path = Path(str(manifest_value)).expanduser()
    if not manifest_path.is_absolute() and not manifest_path.exists():
        manifest_path = Path(__file__).resolve().parent / manifest_path
    split = load_frozen_en4_profile_split(manifest_path)
    if int(split.get("validation_year", -1)) != int(validation_year):
        raise ValueError("Frozen EN4 profile split year does not match val_year.")
    with candidate_path.open("rb") as stream:
        candidate_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if split.get("source_candidate_sha256") != candidate_sha256:
        raise ValueError("Frozen EN4 split manifest does not match candidate file.")

    stage_key = str(config.get(stage, {}).get("cohort", stage))
    if stage_key not in {"validation", "test"}:
        raise ValueError(f"Unsupported EN4 profile split cohort: {stage_key!r}")
    ids_key = f"{stage_key}_source_keys"
    count_key = f"{stage_key}_profile_count"
    manifest_ids = set(split.get(ids_key, ()))
    expected_count = split.get(count_key)
    if expected_count is None or len(manifest_ids) != int(expected_count):
        raise ValueError(
            f"Frozen EN4 {stage_key} cohort count does not match its manifest."
        )
    stage_config = config.get(stage, {})
    target_path_value = stage_config.get("target_profiles_path")
    if not target_path_value:
        raise ValueError(
            f"EN4 {stage} config requires target_profiles_path for its frozen cohort."
        )
    target_path = Path(str(target_path_value)).expanduser()
    if not target_path.is_absolute() and not target_path.exists():
        target_path = Path(__file__).resolve().parent / target_path
    if not target_path.is_file():
        raise FileNotFoundError(f"Frozen EN4 target list does not exist: {target_path}")
    expected_sha256 = stage_config.get("target_profiles_sha256")
    with target_path.open("rb") as stream:
        target_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected_sha256 and target_sha256.lower() != str(expected_sha256).lower():
        raise ValueError(f"Frozen EN4 target-list SHA256 does not match: {target_path}")
    frame = pd.read_parquet(
        target_path, columns=["profile_source_file", "source_profile_idx"]
    )
    if frame.duplicated(["profile_source_file", "source_profile_idx"]).any():
        raise ValueError(f"Frozen EN4 target list contains duplicate rows: {target_path}")
    target_ids = {
        f"{source_file}:{int(source_index)}"
        for source_file, source_index in frame.itertuples(index=False, name=None)
    }
    if len(target_ids) != int(expected_count):
        raise ValueError(
            f"Frozen EN4 {stage_key} target-list count does not match its manifest."
        )
    if target_ids != manifest_ids:
        raise ValueError(
            f"Frozen EN4 {stage_key} target list does not match its manifest cohort."
        )
    return target_ids


def build_en4_archive_holdout_callback(
    *,
    val_dataset: ArgoGeoTIFFGriddedPatchDataset,
    data_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
    output_dir: Path,
) -> EN4ArchiveHoldoutValidation | None:
    """Build an opt-in annual archive holdout without modifying validation inputs."""
    settings = training_cfg.get("training", {})
    cfg = settings.get("en4_archive_holdout", {})
    if not bool(cfg.get("enabled", False)):
        return None
    if settings.get("en4_candidate_eval", {}).get("enabled", False):
        raise ValueError(
            "Disable training.training.en4_candidate_eval.enabled when enabling "
            "en4_archive_holdout; the legacy callback changes shared validation inputs."
        )
    validation_year = data_cfg.get("split", {}).get("val_year")
    if validation_year is None:
        raise ValueError("EN4 archive holdout requires an explicit validation year.")
    path_value = cfg.get("candidate_profiles_path")
    if not path_value:
        raise ValueError("EN4 archive holdout requires candidate_profiles_path.")
    path = Path(path_value).expanduser()
    if not path.is_absolute() and not path.exists():
        path = Path(__file__).resolve().parent / path
    candidates = load_en4_candidate_profiles(
        context=load_dataset_context(val_dataset.root_dir),
        date_year=int(validation_year),
        candidate_profiles_path=path,
        profile_store=val_dataset.argo_store,
        audit_status=AUDIT_STATUS,
        require_quality=True,
        keep_unusable=True,
    )
    validation_cfg = cfg.get("validation", {})
    target_ids = load_frozen_en4_target_ids(
        config=cfg,
        stage="validation",
        validation_year=int(validation_year),
        candidate_path=path,
    )
    evaluation_sampler = str(validation_cfg.get("sampler", "ddim"))
    evaluation_steps = int(
        validation_cfg.get(
            "steps",
            settings.get("validation_sampling", {}).get("ddim_num_timesteps", 100),
        )
    )
    batch_size_per_rank = int(
        cfg.get(
            "batch_size_per_rank",
            cfg.get("batch_size", 4),
        )
    )
    callback = EN4ArchiveHoldoutValidation(
        dataset=val_dataset,
        candidate_df=candidates,
        audit_path=path,
        output_dir=output_dir,
        batch_size_per_rank=batch_size_per_rank,
        seed=int(cfg.get("seed", 7)),
        min_input_profiles=int(cfg.get("min_input_profiles", 8)),
        max_profiles_to_plot=int(cfg.get("max_profiles_to_plot", 4)),
        target_profile_ids=target_ids,
        ddim_num_timesteps=int(
            settings.get("validation_sampling", {}).get("ddim_num_timesteps", 100)
        ),
        evaluation_sampler=evaluation_sampler,
        evaluation_steps=evaluation_steps,
    )
    return callback


def build_en4_archive_test_callback(
    *,
    val_dataset: ArgoGeoTIFFGriddedPatchDataset,
    data_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
    output_dir: Path,
    candidate_df: Any | None = None,
) -> EN4ArchiveTestValidation | None:
    """Build the frozen 60K test cohort, leaving every non-test profile as input."""
    settings = training_cfg.get("training", {})
    cfg = settings.get("en4_archive_holdout", {})
    test_cfg = cfg.get("test", {})
    if not bool(cfg.get("enabled", False)) or not bool(
        test_cfg.get("enabled", cfg.get("test_enabled", True))
    ):
        return None
    validation_year = int(data_cfg.get("split", {}).get("val_year", 2016))
    path = Path(str(cfg["candidate_profiles_path"])).expanduser()
    if not path.is_absolute() and not path.exists():
        path = Path(__file__).resolve().parent / path
    target_ids = load_frozen_en4_target_ids(
        config=cfg,
        stage="test",
        validation_year=validation_year,
        candidate_path=path,
    )
    evaluation_sampler = str(test_cfg.get("sampler", "ddpm"))
    evaluation_steps = int(test_cfg.get("steps", 1000))
    candidates = candidate_df
    if candidates is None:
        candidates = load_en4_candidate_profiles(
            context=load_dataset_context(val_dataset.root_dir),
            date_year=validation_year,
            candidate_profiles_path=path,
            profile_store=val_dataset.argo_store,
            audit_status=AUDIT_STATUS,
            require_quality=True,
            keep_unusable=True,
        )
    return EN4ArchiveTestValidation(
        dataset=val_dataset,
        candidate_df=candidates,
        audit_path=path,
        output_dir=output_dir,
        batch_size_per_rank=int(
            cfg.get("batch_size_per_rank", cfg.get("batch_size", 16))
        ),
        seed=int(cfg.get("seed", 7)),
        min_input_profiles=int(cfg.get("min_input_profiles", 0)),
        max_profiles_to_plot=int(cfg.get("max_profiles_to_plot", 4)),
        target_profile_ids=target_ids,
        metric_prefix="test/en4_archive_holdout",
        ddim_num_timesteps=int(
            settings.get("validation_sampling", {}).get("ddim_num_timesteps", 100)
        ),
        evaluation_sampler=evaluation_sampler,
        evaluation_steps=evaluation_steps,
    )


def build_en4_candidate_validation_callback(
    *,
    val_dataset: ArgoGeoTIFFGriddedPatchDataset,
    data_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
) -> EN4CandidateValidationCallback | None:
    """Configure the optional exact-profile EN4 comparison for validation epochs."""
    validation_cfg = training_cfg.get("training", {}).get("en4_candidate_eval", {})
    if not bool(validation_cfg.get("enabled", False)):
        return None
    candidate_path_value = validation_cfg.get("candidate_profiles_path")
    if not candidate_path_value:
        raise ValueError(
            "training.en4_candidate_eval.candidate_profiles_path is required when "
            "candidate evaluation is enabled."
        )
    candidate_path = Path(str(candidate_path_value)).expanduser()
    if not candidate_path.is_absolute() and not candidate_path.exists():
        candidate_path = Path(__file__).resolve().parent / candidate_path
    if not candidate_path.is_file():
        raise FileNotFoundError(
            f"EN4 candidate profile parquet does not exist: {candidate_path}"
        )
    validation_year = int(data_cfg.get("split", {}).get("val_year", 2016))
    context = load_dataset_context(val_dataset.root_dir)
    candidate_df = load_en4_candidate_profiles(
        context=context,
        date_year=validation_year,
        candidate_profiles_path=candidate_path,
        audit_status=EN4_CANDIDATE_AUDIT_STATUS,
        profile_store=val_dataset.argo_store,
    )
    return EN4CandidateValidationCallback(
        dataset=val_dataset,
        candidate_df=candidate_df,
        holdout_fraction=float(validation_cfg.get("holdout_fraction", 0.2)),
        min_input_profiles=int(validation_cfg.get("min_input_profiles", 8)),
        max_patches=(
            None
            if validation_cfg.get("max_patches") is None
            else int(validation_cfg["max_patches"])
        ),
        max_profiles_to_plot=(
            None
            if validation_cfg.get("max_profiles_to_plot") is None
            else int(validation_cfg["max_profiles_to_plot"])
        ),
        max_patch_images_to_log=int(validation_cfg.get("max_patch_images_to_log", 3)),
        patch_batch_size=int(validation_cfg.get("patch_batch_size", 8)),
        random_seed=int(validation_cfg.get("seed", 7)),
        image_depths_m=tuple(
            float(value)
            for value in validation_cfg.get("image_depths_m", (0.0, 100.0, 500.0))
        ),
    )


def build_hard_region_validation_callback(
    *,
    val_dataset: ArgoGeoTIFFGriddedPatchDataset,
    data_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
) -> HardRegionValidationCallback | None:
    """Configure the fixed 2016 hard-region GLORYS validation callback."""
    validation_cfg = training_cfg.get("training", {}).get("hard_region_eval", {})
    if not bool(validation_cfg.get("enabled", False)):
        return None
    regions_path_value = validation_cfg.get("regions_path")
    if not regions_path_value:
        raise ValueError(
            "training.hard_region_eval.regions_path is required when hard-region "
            "validation is enabled."
        )
    regions_path = Path(str(regions_path_value)).expanduser()
    if not regions_path.is_absolute() and not regions_path.exists():
        regions_path = Path(__file__).resolve().parent / regions_path
    if not regions_path.is_file():
        raise FileNotFoundError(
            f"Hard-region definition file does not exist: {regions_path}"
        )
    validation_year = int(data_cfg.get("split", {}).get("val_year", 2016))
    evaluation_year = int(validation_cfg.get("evaluation_year", validation_year))
    if evaluation_year != validation_year:
        raise ValueError(
            "training.hard_region_eval.evaluation_year must match "
            f"data.split.val_year ({validation_year})."
        )
    return HardRegionValidationCallback(
        dataset=val_dataset,
        regions_path=regions_path,
        evaluation_year=evaluation_year,
        max_patches_per_region=int(validation_cfg.get("max_patches_per_region", 1)),
        random_seed=int(validation_cfg.get("seed", 7)),
        image_depths_m=tuple(
            float(value)
            for value in validation_cfg.get("image_depths_m", (0.0, 100.0, 500.0))
        ),
    )


def build_italian_validation_callback_for_model(
    *,
    data_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
    data_config_path: str | Path,
    test_mode: bool = False,
) -> pl.Callback | None:
    """Build the independent Italian validation callback from resolved configs."""
    italian_cfg = training_cfg.get("training", {}).get("italian_validation", {})
    if not bool(italian_cfg.get("enabled", False)):
        return None
    return build_italian_validation_callback(
        italian_cfg,
        data_config=data_cfg,
        training_config=training_cfg,
        data_config_path=data_config_path,
        test_mode=test_mode,
    )


def resolve_resume_ckpt_path(model_cfg: dict[str, Any]) -> str | None:
    # Accept false/null to start fresh; otherwise require a valid checkpoint path string.
    """Resolve and validate resume ckpt path.

    Args:
        model_cfg (dict[str, Any]): Configuration dictionary or section.

    Returns:
        str | None: Computed output value.
    """
    resume_cfg = model_cfg.get("model", {}).get("resume_checkpoint", False)
    if resume_cfg is False or resume_cfg is None:
        return None
    if not isinstance(resume_cfg, str):
        raise ValueError(
            "model.resume_checkpoint must be false/null or a checkpoint path string."
        )

    ckpt_path = Path(resume_cfg).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    return str(ckpt_path)


def resolve_load_checkpoint_only(model_cfg: dict[str, Any]) -> bool:
    """Resolve whether checkpoint loading should restore only model weights.

    Args:
        model_cfg (dict[str, Any]): Configuration dictionary or section.

    Returns:
        bool: True when only model weights should be loaded from resume checkpoint.
    """
    load_checkpoint_only = model_cfg.get("model", {}).get("load_checkpoint_only", False)
    if not isinstance(load_checkpoint_only, bool):
        raise ValueError("model.load_checkpoint_only must be true or false.")
    return load_checkpoint_only


def validate_fresh_start(
    *,
    trainer_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
    run_dir: Path,
    explicit_run_dir: bool,
    check_run_directory: bool = True,
) -> None:
    """Reject checkpoint, output-directory, and W&B reuse for fresh runs."""
    if not bool(trainer_cfg.get("require_fresh_start", False)):
        return
    if resolve_resume_ckpt_path(model_cfg) is not None:
        raise ValueError("require_fresh_start forbids model.resume_checkpoint.")
    if resolve_load_checkpoint_only(model_cfg):
        raise ValueError("require_fresh_start forbids model.load_checkpoint_only.")
    # In DDP every rank validates checkpoint and W&B settings, but only rank zero
    # owns the output directory.  Non-zero ranks may observe it after rank zero
    # creates it, which is not evidence that this launch is reusing a run.
    if (
        check_run_directory
        and explicit_run_dir
        and run_dir.exists()
        and any(run_dir.iterdir())
    ):
        raise FileExistsError(
            f"require_fresh_start requires an empty run directory: {run_dir}"
        )
    wandb_cfg = training_cfg.get("wandb", {})
    if wandb_cfg.get("run_id") or wandb_cfg.get("resume") not in (None, False, "never"):
        raise ValueError(
            "require_fresh_start forbids reusing a W&B run id or resume mode."
        )


def load_weights_only_checkpoint(model: torch.nn.Module, ckpt_path: str) -> str:
    """Load only model weights from a checkpoint, preferring EMA weights if present.

    Args:
        model (torch.nn.Module): Model receiving the loaded state dict.
        ckpt_path (str): Checkpoint path to load.

    Returns:
        str: Loaded weight source, either "ema" or "standard".
    """
    return load_checkpoint_weights(model, ckpt_path, strict=True, prefer_ema=True)


# Build process rank defensively across common launchers.
# Preference order avoids local-rank-only false positives in multi-node jobs.
def resolve_global_rank() -> int:
    """Resolve and validate the process global rank."""
    rank_env_keys = ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "LOCAL_RANK")
    for key in rank_env_keys:
        value = os.environ.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except ValueError:
            continue
    return 0


def _implicit_run_stamp() -> str:
    """Return a launch-stable stamp when an external DDP launcher is active."""
    inherited = os.environ.get("DEPTHDIF_RUN_STAMP")
    if inherited:
        return inherited
    for key in ("SLURM_JOB_ID", "TORCHELASTIC_RUN_ID"):
        value = os.environ.get(key)
        if value and value.lower() not in {"none", "null"}:
            # Job and elastic run identifiers are common to all external ranks.
            return f"hpc-{value}"
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _uses_external_distributed_launcher() -> bool:
    """Return whether ranks were started independently by a distributed launcher."""
    return any(
        key in os.environ for key in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK")
    )


def resolve_run_directory(
    run_dir_value: str | None, *, global_rank: int
) -> tuple[Path, str, bool]:
    """Resolve one run directory shared by all ranks in a training launch.

    Lightning's spawned workers inherit ``DEPTHDIF_RUN_DIR`` from the launcher
    process.  External launchers cannot receive a value set by rank zero, so they
    instead derive the same directory from their Slurm or elastic launch ID.
    """
    explicit = run_dir_value is not None
    run_stamp = _implicit_run_stamp()
    if explicit:
        return Path(run_dir_value).expanduser(), run_stamp, True

    inherited = os.environ.get("DEPTHDIF_RUN_DIR")
    if global_rank != 0 and inherited:
        return Path(inherited), run_stamp, False
    return Path("logs") / run_stamp, run_stamp, False


class ResolvedBatchMetadata(pl.Callback):
    """Record the global-batch resolution after Lightning has established DDP."""

    def __init__(self, run_dir: Path) -> None:
        """Initialize the callback with the directory for rank-zero metadata."""
        super().__init__()
        self.run_dir = run_dir

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Persist batch metadata using the trainer's actual world size."""
        datamodule = trainer.datamodule
        resolver = getattr(datamodule, "resolved_train_batch_metadata", None)
        if not callable(resolver):
            return
        metadata = resolver()
        if metadata is None:
            return
        if int(metadata["actual_global_batch_size"]) != int(
            metadata["global_batch_size"]
        ):
            raise RuntimeError(
                "Resolved global batch does not match its configured size."
            )
        if not trainer.is_global_zero:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "resolved_training_batch.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if trainer.logger is not None:
            trainer.logger.log_metrics(
                {
                    "training/global_batch_size": float(metadata["global_batch_size"]),
                    "training/local_batch_size": float(metadata["local_batch_size"]),
                    "training/world_size": float(metadata["world_size"]),
                },
                step=trainer.global_step,
            )


# Configure W&B logging and optional model watching.
def resolve_wandb_watch_mode(wandb_cfg: dict[str, Any]) -> str | None:
    # Map explicit booleans to wandb.watch(log=...):
    # - gradients + parameters -> "all"
    # - gradients only -> "gradients"
    # - parameters only -> "parameters"
    # - neither -> disable watch by returning None.
    # Explicit toggles take precedence when provided.
    """Resolve and validate wandb watch mode.

    Args:
        wandb_cfg (dict[str, Any]): Configuration dictionary or section.

    Returns:
        str | None: Computed output value.
    """
    has_explicit_toggles = (
        "watch_gradients" in wandb_cfg or "watch_parameters" in wandb_cfg
    )
    if has_explicit_toggles:
        watch_gradients = bool(wandb_cfg.get("watch_gradients", True))
        watch_parameters = bool(wandb_cfg.get("watch_parameters", True))
        if watch_gradients and watch_parameters:
            return "all"
        if watch_gradients:
            return "gradients"
        if watch_parameters:
            return "parameters"
        return None

    # Backward-compatible fallback for older configs using watch_log directly.
    watch_mode = wandb_cfg.get("watch_log", "all")
    if watch_mode is None or watch_mode is False:
        return None
    normalized = str(watch_mode).strip().lower()
    if normalized in {"none", "false", "off"}:
        return None
    return str(watch_mode)


def build_wandb_logger(
    training_cfg: dict[str, Any],
    model: pl.LightningModule,
    run_config: dict[str, Any] | None = None,
) -> WandbLogger:
    # Build logger from config first; watch settings are attached conditionally below.
    """Build and return wandb logger.

    Args:
        training_cfg (dict[str, Any]): Configuration dictionary or section.
        model (pl.LightningModule): Input value.
        run_config (dict[str, Any] | None): Full resolved run configuration.

    Returns:
        WandbLogger: Computed output value.
    """
    wandb_cfg = training_cfg.get("wandb", {})
    resume_value = wandb_cfg.get("resume")
    if resume_value is False:
        resume_value = None
    logger = WandbLogger(
        offline=wandb_cfg.get("offline", False),
        project=wandb_cfg.get("project", "DepthDif"),
        entity=wandb_cfg.get("entity"),
        name=wandb_cfg.get("run_name"),
        id=wandb_cfg.get("run_id"),
        resume=resume_value,
        group=wandb_cfg.get("group"),
        job_type=wandb_cfg.get("job_type"),
        tags=wandb_cfg.get("tags"),
        log_model=wandb_cfg.get("log_model", "all"),
        config=run_config if run_config is not None else training_cfg,
    )

    # Only attach wandb.watch when watch_mode resolves to a valid mode.
    # Returning None from resolve_wandb_watch_mode disables watch entirely.
    watch_mode = resolve_wandb_watch_mode(wandb_cfg)
    if watch_mode is not None:
        logger.watch(
            model,
            log=watch_mode,
            log_freq=int(wandb_cfg.get("watch_log_freq", 25)),
            log_graph=bool(wandb_cfg.get("watch_log_graph", False)),
        )
    return logger


def build_early_stopping_callback(
    training_cfg: dict[str, Any],
) -> EarlyStopping | None:
    """Build the optional validation-loss early-stopping callback."""
    trainer_cfg = training_cfg.get("trainer", {})
    callback_cfg = trainer_cfg.get("early_stopping", {})
    if callback_cfg is None or callback_cfg is False:
        return None
    if not isinstance(callback_cfg, dict):
        raise ValueError("training.trainer.early_stopping must be a mapping.")
    if not parse_config_bool(
        callback_cfg.get("enabled", False),
        key="training.trainer.early_stopping.enabled",
    ):
        return None
    patience = int(callback_cfg.get("patience", 5))
    if patience < 0:
        raise ValueError("training.trainer.early_stopping.patience must be >= 0.")
    mode = str(callback_cfg.get("mode", "min")).strip().lower()
    if mode not in {"min", "max"}:
        raise ValueError("training.trainer.early_stopping.mode must be min or max.")
    return EarlyStopping(
        monitor=str(callback_cfg.get("monitor", "val/loss_ckpt")),
        mode=mode,
        patience=patience,
        min_delta=float(callback_cfg.get("min_delta", 0.0)),
        check_finite=bool(callback_cfg.get("check_finite", True)),
        verbose=bool(callback_cfg.get("verbose", True)),
    )


def upload_configs_to_wandb(logger: WandbLogger, config_paths: list[str]) -> None:
    # In offline/disabled logger modes experiment may be unavailable.
    """Upload configs to wandb to experiment tracking.

    Args:
        logger (WandbLogger): Logger instance used for experiment tracking.
        config_paths (list[str]): Path to an input or output file.

    Returns:
        None: No value is returned.
    """
    experiment = getattr(logger, "experiment", None)
    if experiment is None:
        return

    # Upload exact local config files so each run can be reproduced from W&B artifacts.
    for cfg_path in config_paths:
        path = Path(cfg_path)
        if path.is_file():
            # Store configs as run files for reproducibility and easy download from UI.
            experiment.save(str(path.resolve()), policy="now")


def resolve_dataset_variant(ds_cfg: dict[str, Any], data_config_path: str) -> str:
    """Resolve and validate dataset variant.

    Args:
        ds_cfg (dict[str, Any]): Configuration dictionary or section.
        data_config_path (str): Path to an input or output file.

    Returns:
        str: Computed scalar output.
    """
    variant = ds_cfg_value(
        ds_cfg,
        "core.dataset_variant",
        "dataset_variant",
        default="argo_geotiff_gridded",
    )
    _ = data_config_path
    return str(variant).strip().lower()


def ds_cfg_value(
    ds_cfg: dict[str, Any],
    nested_key: str,
    flat_key: str,
    *,
    default: Any,
) -> Any:
    """Read nested dataset config."""
    node: Any = ds_cfg
    for part in nested_key.split("."):
        if not isinstance(node, dict) or part not in node:
            node = None
            break
        node = node[part]
    if node is not None:
        return node
    _ = flat_key
    return default


def build_dataset(
    data_config_path: str,
    ds_cfg: dict[str, Any],
    *,
    split: str,
) -> torch.utils.data.Dataset:
    # Keep one active dataset path so stale configs fail loudly.
    """Build and return dataset.

    Args:
        data_config_path (str): Path to an input or output file.
        ds_cfg (dict[str, Any]): Configuration dictionary or section.
        split (str): Dataset split label to instantiate.

    Returns:
        torch.utils.data.Dataset: Computed output value.
    """
    dataset_variant = resolve_dataset_variant(ds_cfg, data_config_path)
    if dataset_variant == "argo_geotiff_gridded":
        return ArgoGeoTIFFGriddedPatchDataset.from_config(
            data_config_path,
            split=split,
        )
    raise ValueError(
        "Unsupported dataset variant in data config. "
        f"Got '{dataset_variant}', expected one of "
        "{'argo_geotiff_gridded'}."
    )


def resolve_model_type(model_cfg: dict[str, Any]) -> str:
    """Resolve and validate model type.

    Args:
        model_cfg (dict[str, Any]): Configuration dictionary or section.

    Returns:
        str: Computed scalar output.
    """
    model_type = str(
        model_cfg.get("model", {}).get("model_type", "cond_px_dif")
    ).strip()
    supported_model_types = (
        "cond_px_dif",
        "latent_cond_dif",
        "idw_baseline",
        "lstm_baseline",
        "cnn_baseline",
        "unet_baseline",
        "unet2d_baseline",
    )
    if model_type in supported_model_types:
        return model_type
    supported = "', '".join(supported_model_types)
    raise ValueError(
        "Unsupported model.model_type value "
        f"'{model_type}'. Supported values: '{supported}'."
    )


def parse_config_bool(value: Any, *, key: str) -> bool:
    """Parse a strict boolean value from YAML config data."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "on", "1"}:
            return True
        if normalized in {"false", "no", "off", "0"}:
            return False
    raise ValueError(f"{key} must be a boolean value.")


def build_ema_callback(model_cfg: dict[str, Any]) -> EMA | None:
    """Build the optional EMA callback from model config."""
    ema_cfg = model_cfg.get("model", {}).get("ema", {})
    if ema_cfg is None or ema_cfg is False:
        return None
    if not isinstance(ema_cfg, dict):
        raise ValueError("model.ema must be a mapping, false, or null.")
    if not parse_config_bool(ema_cfg.get("enabled", False), key="model.ema.enabled"):
        return None

    decay = float(ema_cfg.get("decay", 0.9999))
    if not (0.0 <= decay < 1.0):
        raise ValueError("model.ema.decay must be >= 0.0 and < 1.0.")

    apply_every_n_steps = int(
        ema_cfg.get(
            "apply_every_n_steps",
            ema_cfg.get("apply_ema_every_n_steps", 1),
        )
    )
    if apply_every_n_steps < 1:
        raise ValueError("model.ema.apply_every_n_steps must be >= 1.")

    start_step = int(ema_cfg.get("start_step", 0))
    if start_step < 0:
        raise ValueError("model.ema.start_step must be >= 0.")

    return EMA(
        decay=decay,
        apply_ema_every_n_steps=apply_every_n_steps,
        start_step=start_step,
        save_ema_weights_in_callback_state=parse_config_bool(
            ema_cfg.get("save_ema_weights_in_callback_state", True),
            key="model.ema.save_ema_weights_in_callback_state",
        ),
        evaluate_ema_weights_instead=parse_config_bool(
            ema_cfg.get("evaluate_ema_weights_instead", True),
            key="model.ema.evaluate_ema_weights_instead",
        ),
    )


def main(
    config_path_value: str = PIXEL_TRAINING_CONFIG_PATH,
    overrides: list[str] | None = None,
    fast_dev_run: int = 0,
    scenario: str | None = None,
    run_dir_value: str | None = None,
    test_only: bool = False,
) -> None:
    """Run the script entry point.

    Args:
        config_path_value (str): Path to the pixel training super-config.
        overrides (list[str] | None): Optional config overrides from CLI.
        fast_dev_run (int): Number of fast-dev-run batches.
        scenario (str | None): Optional high-level training scenario.
        run_dir_value (str | None): Optional explicit output directory.
        test_only (bool): Run only the configured EN4 and Italian test cohorts.

    Returns:
        None: No value is returned.
    """
    # Determine rank before creating any run-scoped folders/files.
    global_rank = resolve_global_rank()
    is_global_zero = global_rank == 0

    # Create one run directory per launch; workers reuse the parent directory.
    run_dir, run_stamp, explicit_run_dir = resolve_run_directory(
        run_dir_value, global_rank=global_rank
    )
    runtime_cfg_dir = (
        Path("/tmp/depthdif_runtime_configs")
        / f"{run_stamp}_{os.getpid()}_{global_rank}"
    )
    # Resolve the trainer section early because fresh-start checks must happen
    # before any checkpoint or logger state is created.
    preflight_bundle = load_pixel_training_config(
        config_path_value=config_path_value,
        scenario_override=scenario,
        overrides=list(overrides or []),
        runtime_config_dir=runtime_cfg_dir,
        snapshot_dir=None,
        write_snapshots=False,
    )
    preflight_training_cfg = preflight_bundle.training_cfg
    preflight_trainer_cfg = preflight_training_cfg.get("trainer", {})
    validate_fresh_start(
        trainer_cfg=preflight_trainer_cfg,
        model_cfg=preflight_bundle.model_cfg,
        training_cfg=preflight_training_cfg,
        run_dir=run_dir,
        explicit_run_dir=explicit_run_dir,
        check_run_directory=is_global_zero,
    )
    if is_global_zero:
        if run_dir_value is None:
            suffix = 1
            while run_dir.exists():
                if _uses_external_distributed_launcher():
                    raise FileExistsError(
                        "Implicit distributed run directory already exists: "
                        f"{run_dir}. Pass --run-dir to choose a fresh shared path."
                    )
                run_dir = Path("logs") / f"{run_stamp}_{suffix:02d}"
                suffix += 1
        # Explicit run directories are reusable for interrupted-run validation
        # snapshots; the suite launcher owns collision and resume decisions.
        run_dir.mkdir(parents=True, exist_ok=run_dir_value is not None)
        # Lightning-spawned workers inherit this exact collision-free path.
        os.environ["DEPTHDIF_RUN_DIR"] = str(run_dir.resolve())
        os.environ["DEPTHDIF_RUN_STAMP"] = run_stamp

    config_bundle = load_pixel_training_config(
        config_path_value=config_path_value,
        scenario_override=scenario,
        overrides=list(overrides or []),
        runtime_config_dir=runtime_cfg_dir,
        snapshot_dir=run_dir,
        write_snapshots=is_global_zero,
    )
    model_cfg = config_bundle.model_cfg
    training_cfg = config_bundle.training_cfg
    data_cfg = config_bundle.data_cfg
    effective_model_config_path = config_bundle.effective_model_config_path
    effective_data_config_path = config_bundle.effective_data_config_path
    effective_training_config_path = config_bundle.effective_training_config_path
    uploaded_config_paths = config_bundle.uploaded_config_paths

    # CPU preflight creates a missing background before dataset/model construction.
    prepare_training_climatology(data_cfg, model_cfg)

    # Resolve checkpoint paths once so failure happens early before trainer/model setup.
    resume_ckpt_path = resolve_resume_ckpt_path(model_cfg)
    if test_only and resume_ckpt_path is None:
        raise ValueError("--skip-training requires model.resume_checkpoint.")
    load_checkpoint_only = resolve_load_checkpoint_only(model_cfg)
    trainer_cfg = training_cfg.get("trainer", model_cfg.get("trainer", {}))
    model_type = resolve_model_type(model_cfg)

    trainer_seed = trainer_cfg.get("seed")
    if trainer_seed is not None:
        # Seed model initialization, shuffling, and worker RNGs from one recorded value.
        pl.seed_everything(int(trainer_seed), workers=True)

    # Use Tensor Cores efficiently for fp16/bf16 mixed precision.
    torch.set_float32_matmul_precision(str(trainer_cfg.get("matmul_precision", "high")))

    # Reduce noisy framework warnings that are not actionable for this training loop.
    if bool(trainer_cfg.get("suppress_accumulate_grad_stream_mismatch_warning", True)):
        torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    if bool(trainer_cfg.get("suppress_lightning_pytree_warning", True)):
        warnings.filterwarnings(
            "ignore",
            message=r".*LeafSpec.*deprecated.*",
            module=r"pytorch_lightning\.utilities\._pytree",
            category=Warning,
        )

    # Build EO-conditioned multiband dataset from config.
    ds_cfg = data_cfg.get("dataset", {})
    split_cfg = data_cfg.get("split", {})
    # Training config provides defaults; selected data configs can override
    # loader behavior because NetCDF and GeoTIFF backends have different I/O costs.
    dataloader_cfg = dict(training_cfg.get("dataloader", {}))
    data_dataloader_cfg = data_cfg.get("dataloader", {})
    if isinstance(data_dataloader_cfg, dict):
        dataloader_cfg.update(data_dataloader_cfg)
    global_batch_size = dataloader_cfg.get("global_batch_size")
    if global_batch_size is not None:
        global_batch_size = int(global_batch_size)
        if global_batch_size < 1:
            raise ValueError("dataloader.global_batch_size must be positive.")
        accumulation = int(trainer_cfg.get("accumulate_grad_batches", 1))
        if accumulation != 1:
            raise ValueError(
                "dataloader.global_batch_size requires "
                "trainer.accumulate_grad_batches=1."
            )
        dataloader_cfg["global_batch_size"] = global_batch_size
    dataloader_type = (
        str(
            ds_cfg_value(
                ds_cfg, "core.dataloader_type", "dataloader_type", default="light"
            )
        )
        .strip()
        .lower()
    )
    if dataloader_type != "light":
        raise ValueError(
            f"Only 'light' dataloader_type is supported in this runner; got '{dataloader_type}'."
        )
    raw_output_fields = model_cfg.get("model", {}).get("output_fields", ["temperature"])
    output_fields = (
        [raw_output_fields]
        if isinstance(raw_output_fields, str)
        else list(raw_output_fields or ["temperature"])
    )
    include_salinity = bool(
        ds_cfg_value(
            ds_cfg,
            "output.include_salinity",
            "include_salinity",
            default=False,
        )
    )
    if "salinity" in output_fields and not include_salinity:
        raise ValueError(
            "Joint temperature+salinity training requires "
            "data.dataset.output.include_salinity=true so the dataloader returns "
            "x_salinity/y_salinity tensors."
        )
    # Instantiate dataset variant and inject EO dropout probability from data config.
    # Train/val datasets are instantiated separately so dataset split labels are respected.
    train_dataset = build_dataset(
        data_config_path=effective_data_config_path,
        ds_cfg=ds_cfg,
        split="train",
    )
    val_dataset = build_dataset(
        data_config_path=effective_data_config_path,
        ds_cfg=ds_cfg,
        split="val",
    )
    eo_dropout_prob = float(
        max(
            0.0,
            min(
                1.0,
                float(
                    ds_cfg_value(
                        ds_cfg,
                        "conditioning.eo_dropout_prob",
                        "eo_dropout_prob",
                        default=0.0,
                    )
                ),
            ),
        )
    )
    for dataset in (train_dataset, val_dataset):
        if hasattr(dataset, "eo_dropout_prob"):
            dataset.eo_dropout_prob = eo_dropout_prob
    datamodule = DepthTileDataModule(
        dataset=train_dataset,
        val_dataset=val_dataset,
        dataloader_cfg=dataloader_cfg,
        val_fraction=float(split_cfg.get("val_fraction", 0.2)),
        seed=int(ds_cfg_value(ds_cfg, "runtime.random_seed", "random_seed", default=7)),
    )
    en4_archive_callback = build_en4_archive_holdout_callback(
        val_dataset=val_dataset,
        data_cfg=data_cfg,
        training_cfg=training_cfg,
        output_dir=run_dir,
    )
    en4_archive_test_callback = build_en4_archive_test_callback(
        val_dataset=val_dataset,
        data_cfg=data_cfg,
        training_cfg=training_cfg,
        output_dir=run_dir,
        candidate_df=(
            None if en4_archive_callback is None else en4_archive_callback.candidates
        ),
    )
    en4_candidate_callback = build_en4_candidate_validation_callback(
        val_dataset=val_dataset,
        data_cfg=data_cfg,
        training_cfg=training_cfg,
    )
    if en4_candidate_callback is not None:
        datamodule.set_candidate_validation_dataset(
            en4_candidate_callback.validation_dataset,
            batch_size=en4_candidate_callback.patch_batch_size,
        )
    hard_region_callback = build_hard_region_validation_callback(
        val_dataset=val_dataset,
        data_cfg=data_cfg,
        training_cfg=training_cfg,
    )

    if model_type == "idw_baseline":
        model = IDWInterpolationBaseline.from_config(
            model_config_path=effective_model_config_path,
            data_config_path=effective_data_config_path,
            training_config_path=effective_training_config_path,
            datamodule=datamodule,
        )
    elif model_type == "lstm_baseline":
        model = PointwiseLSTMBaseline.from_config(
            model_config_path=effective_model_config_path,
            data_config_path=effective_data_config_path,
            training_config_path=effective_training_config_path,
            datamodule=datamodule,
        )
    elif model_type == "cnn_baseline":
        model = ProfileCNNInfillingBaseline.from_config(
            model_config_path=effective_model_config_path,
            data_config_path=effective_data_config_path,
            training_config_path=effective_training_config_path,
            datamodule=datamodule,
        )
    elif model_type == "unet_baseline":
        model = UNetInfillingBaseline.from_config(
            model_config_path=effective_model_config_path,
            data_config_path=effective_data_config_path,
            training_config_path=effective_training_config_path,
            datamodule=datamodule,
        )
    elif model_type == "unet2d_baseline":
        model = UNet2DInfillingBaseline.from_config(
            model_config_path=effective_model_config_path,
            data_config_path=effective_data_config_path,
            training_config_path=effective_training_config_path,
            datamodule=datamodule,
        )
    elif model_type == "latent_cond_dif":
        model = LatentDiffusionConditional.from_config(
            model_config_path=effective_model_config_path,
            data_config_path=effective_data_config_path,
            training_config_path=effective_training_config_path,
            datamodule=datamodule,
        )
    elif model_type == "cond_px_dif":
        # Instantiate the pixel model from the effective super-config materialization.
        model = PixelDiffusionConditional.from_config(
            model_config_path=effective_model_config_path,
            data_config_path=effective_data_config_path,
            training_config_path=effective_training_config_path,
            datamodule=datamodule,
        )
    else:
        raise ValueError(
            "train.py supports model_type='cond_px_dif', 'idw_baseline', "
            "'lstm_baseline', 'cnn_baseline', 'unet_baseline', or 'unet2d_baseline'."
        )
    italian_validation_callback = build_italian_validation_callback_for_model(
        data_cfg=data_cfg,
        training_cfg=training_cfg,
        data_config_path=effective_data_config_path,
    )
    italian_test_callback = build_italian_validation_callback_for_model(
        data_cfg=data_cfg,
        training_cfg=training_cfg,
        data_config_path=effective_data_config_path,
        test_mode=True,
    )
    if italian_validation_callback is not None:
        # Keep evaluation evidence with this run's checkpoints, independent of W&B's cache.
        italian_validation_callback.output_dir = run_dir
    if italian_test_callback is not None:
        italian_test_callback.output_dir = run_dir
    if (
        italian_validation_callback is not None
        and italian_test_callback is not None
        and sorted(italian_validation_callback.profiles.profile_id.astype(str))
        != sorted(italian_test_callback.profiles.profile_id.astype(str))
    ):
        raise ValueError("Italian validation and test cohorts must be identical.")
    if resume_ckpt_path is not None and load_checkpoint_only:
        # Weight-only loading intentionally skips optimizer, scheduler, and trainer state.
        weight_source = load_weights_only_checkpoint(model, resume_ckpt_path)
        print(
            f"Loaded {weight_source} model weights from checkpoint: {resume_ckpt_path}"
        )

    # Set up experiment tracking and best-checkpoint saving.
    # Log the resolved super-config so W&B records scenario-derived and CLI values.
    run_config = {
        "scenario": config_bundle.scenario,
        "data": data_cfg,
        **model_cfg,
        "training": training_cfg,
    }
    if global_batch_size is not None:
        run_config.setdefault("training", {}).setdefault("dataloader", {})[
            "configured_global_batch_size"
        ] = global_batch_size
    logger = build_wandb_logger(training_cfg, model, run_config=run_config)
    if is_global_zero:
        # Avoid duplicate uploads from DDP worker ranks.
        upload_configs_to_wandb(
            logger,
            uploaded_config_paths,
        )
    # Save the best checkpoint by monitored validation metric.
    checkpoint_monitor = str(
        trainer_cfg.get("ckpt_monitor", FULL_RECONSTRUCTION_MONITOR)
    )
    checkpoint_mode = str(trainer_cfg.get("ckpt_mode", "min"))
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(run_dir),
        filename="best-epoch{epoch:03d}-step{step:09d}",
        monitor=checkpoint_monitor,
        mode=checkpoint_mode,
        save_top_k=3,
        save_last=False,
        save_on_train_epoch_end=False,
    )
    # Keep last.ckpt independent of top-k improvements and save it on failures.
    checkpoint_every_n_train_steps = trainer_cfg.get(
        "checkpoint_every_n_train_steps", None
    )
    if checkpoint_every_n_train_steps is not None:
        checkpoint_every_n_train_steps = int(checkpoint_every_n_train_steps)
        if checkpoint_every_n_train_steps < 1:
            raise ValueError(
                "trainer.checkpoint_every_n_train_steps must be >= 1 when set."
            )
    latest_checkpoint_callback = ModelCheckpoint(
        dirpath=str(run_dir),
        filename="last",
        monitor=None,
        save_top_k=1,
        save_last=False,
        save_on_exception=True,
        every_n_train_steps=checkpoint_every_n_train_steps,
        save_on_train_epoch_end=checkpoint_every_n_train_steps is None,
        enable_version_counter=False,
    )
    lr_monitor_callback = LearningRateMonitor(
        logging_interval=str(trainer_cfg.get("lr_logging_interval", "epoch"))
    )
    baseline_model_types = {
        "idw_baseline",
        "lstm_baseline",
        "cnn_baseline",
        "unet_baseline",
        "unet2d_baseline",
    }
    ema_callback = (
        None if model_type in baseline_model_types else build_ema_callback(model_cfg)
    )
    callbacks: list[pl.Callback] = []
    if not test_only:
        callbacks.extend([checkpoint_callback, latest_checkpoint_callback])
        if model_type != "idw_baseline":
            callbacks.append(lr_monitor_callback)
        if ema_callback is not None:
            # Restore raw training weights before ModelCheckpoint writes resume state.
            callbacks = [
                ema_callback,
                checkpoint_callback,
                latest_checkpoint_callback,
                lr_monitor_callback,
            ]
        early_stopping_callback = build_early_stopping_callback(training_cfg)
        if early_stopping_callback is not None:
            callbacks.append(early_stopping_callback)
    elif test_only and ema_callback is not None and not load_checkpoint_only:
        # Restore EMA state from a full checkpoint for test-only evaluation.
        callbacks.append(ema_callback)
    if en4_candidate_callback is not None:
        callbacks.append(en4_candidate_callback)
    if en4_archive_callback is not None:
        callbacks.append(en4_archive_callback)
    if en4_archive_test_callback is not None:
        callbacks.append(en4_archive_test_callback)
    if hard_region_callback is not None:
        callbacks.append(hard_region_callback)
    if italian_validation_callback is not None:
        callbacks.append(italian_validation_callback)
    if italian_test_callback is not None:
        callbacks.append(italian_test_callback)
    reconstruction_cfg = training_cfg.get("training", {}).get("reconstruction_eval", {})
    reconstruction_callback = FullReconstructionValidation(
        dataset=val_dataset,
        output_dir=run_dir,
        sample_count=int(reconstruction_cfg.get("sample_count", 128)),
        batch_size=int(reconstruction_cfg.get("batch_size", 4)),
        seed=int(reconstruction_cfg.get("seed", 7)),
    )
    # EMA must be active during reconstruction, and the checkpoint callback
    # must observe its metric after this callback logs it.
    callbacks.insert(1 if ema_callback is not None else 0, reconstruction_callback)
    callbacks.append(ResolvedBatchMetadata(run_dir))

    # Build device settings from config
    num_gpus = trainer_cfg.get("num_gpus", None)
    # Keep backward compatibility with legacy num_gpus while supporting Lightning auto config.
    if num_gpus is not None:
        num_gpus = int(num_gpus)
        accelerator = "gpu" if num_gpus > 0 else "cpu"
        devices = num_gpus if num_gpus > 0 else 1
    else:
        accelerator = trainer_cfg.get("accelerator", "auto")
        devices = trainer_cfg.get("devices", "auto")

    # Optional hard cap on number of validation batches per epoch.
    val_batches_per_epoch = trainer_cfg.get("val_batches_per_epoch", None)
    if val_batches_per_epoch is not None:
        limit_val_batches = int(val_batches_per_epoch)
        if limit_val_batches < 1:
            raise ValueError("trainer.val_batches_per_epoch must be >= 1 when set.")
    else:
        # Lightning-native value: float fraction (0-1] or int batch count.
        limit_val_batches = trainer_cfg.get("limit_val_batches", 1.0)

    # A fixed batch count can define short logical epochs over very large datasets.
    limit_train_batches = trainer_cfg.get("limit_train_batches", 1.0)
    if isinstance(limit_train_batches, int) and limit_train_batches < 1:
        raise ValueError("trainer.limit_train_batches must be >= 1 when integer.")

    # Trainer configuration is fully driven from the resolved super-config.
    trainer = pl.Trainer(
        max_epochs=int(trainer_cfg.get("max_epochs", 100)),
        max_time=trainer_cfg.get("max_time", None),
        accelerator=accelerator,
        devices=devices,
        strategy=trainer_cfg.get("strategy", "auto"),
        precision=trainer_cfg.get("precision", "32-true"),
        fast_dev_run=int(fast_dev_run) if int(fast_dev_run) > 0 else False,
        # Keep sanity checks enabled by default, but model-side logic keeps them lightweight.
        num_sanity_val_steps=int(trainer_cfg.get("num_sanity_val_steps", 2)),
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=int(trainer_cfg.get("log_every_n_steps", 1)),
        val_check_interval=trainer_cfg.get("val_check_interval", 1.0),
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        limit_test_batches=1,
        enable_model_summary=bool(trainer_cfg.get("enable_model_summary", True)),
        gradient_clip_val=float(trainer_cfg.get("gradient_clip_val", 0.0)),
        accumulate_grad_batches=int(trainer_cfg.get("accumulate_grad_batches", 1)),
    )

    if is_global_zero:
        # Print dataset sample counts explicitly because Lightning startup output
        # focuses on batch counts and device setup rather than total examples.
        print(
            "Dataset summary: "
            f"train_samples={len(train_dataset)}, val_samples={len(val_dataset)}"
        )
        finetune_summary = getattr(train_dataset, "finetune_sampling_summary", None)
        if isinstance(finetune_summary, dict) and finetune_summary.get("applied"):
            print(
                "Finetune sampling summary: "
                f"hard_rows={finetune_summary.get('hard_rows')}, "
                f"easy_rows={finetune_summary.get('easy_rows')}, "
                f"actual_hard_fraction="
                f"{float(finetune_summary.get('actual_hard_fraction', 0.0)):.3f}"
            )

    if not test_only:
        # Start from scratch or restore the complete optimizer/trainer state.
        fit_ckpt_path = None if load_checkpoint_only else resume_ckpt_path
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=fit_ckpt_path)
        # Preserve the established handoff artifact in addition to last.ckpt.
        trainer.save_checkpoint(str(run_dir / "final.ckpt"))
    test_ckpt_path = (
        None if load_checkpoint_only else resume_ckpt_path
    ) if test_only else None
    trainer.test(
        model=model,
        dataloaders=datamodule.val_dataloader(),
        ckpt_path=test_ckpt_path,
        verbose=False,
    )


def parse_args() -> argparse.Namespace:
    # Keep CLI names stable and map aliases to canonical destination keys.
    """Parse command-line arguments for this script."""
    parser = argparse.ArgumentParser(description="Train DepthDif models.")
    parser.add_argument(
        "--config",
        default=PIXEL_TRAINING_CONFIG_PATH,
        dest="config_path",
        help="Path to the pixel training super-config yaml.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="config_overrides",
        metavar="TARGET=VALUE",
        help=(
            "Override config values. Format: "
            "<data|training|model>.<nested.path>=<yaml_value>. "
            "Repeat --set for multiple overrides."
        ),
    )
    parser.add_argument(
        "--fast_dev_run",
        "--fast-dev-run",
        type=int,
        default=0,
        dest="fast_dev_run",
        help="Run N batches for debugging (0 disables it, 1 behaves like true).",
    )
    parser.add_argument(
        "--scenario",
        choices=sorted(PIXEL_SCENARIOS),
        default=None,
        help="High-level pixel training scenario; derives data/model channel settings.",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Optional explicit directory for checkpoints and resolved config snapshots.",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        dest="test_only",
        help="Skip fitting and validation; run only the EN4 and Italian test cohorts.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        config_path_value=args.config_path,
        overrides=args.config_overrides,
        fast_dev_run=args.fast_dev_run,
        scenario=args.scenario,
        run_dir_value=args.run_dir,
        test_only=bool(args.test_only),
    )

"""
# Training quick start (single command):
python train.py --scenario temperature

# Sweep quick start (single command):
./src/depth_recon/scripts/start_occlusion_sweep.sh
"""
