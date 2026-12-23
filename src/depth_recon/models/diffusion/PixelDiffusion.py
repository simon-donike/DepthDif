from __future__ import annotations

import gc
import hashlib
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
import torchvision.transforms.functional as tvf
import yaml

from .DenoisingDiffusionProcess import (
    DDIM_Sampler,
    DenoisingDiffusionConditionalProcess,
)
from depth_recon.configs.config_resolver_pixel import load_pixel_training_config
from depth_recon.losses import AmbientOceanLoss
from depth_recon.paths import resolve_config_path
from depth_recon.utils.normalizations import (
    PLOT_CMAP,
    PLOT_SALINITY_CMAP,
    salinity_normalize,
    temperature_normalize,
)
from depth_recon.utils.stretching import minmax_stretch
from depth_recon.utils.validation_denoise import (
    average_observed_argo_pixels_per_image,
    log_wandb_average_depth_errors,
    build_evenly_spaced_capture_steps,
    log_wandb_average_depth_profiles,
    log_wandb_diffusion_schedule_profile,
    log_wandb_conditional_reconstruction_grid,
    log_wandb_denoise_timestep_grid,
    log_wandb_glorys_profile_comparison,
)


class PixelDiffusionConditional(pl.LightningModule):
    # Prefixes that are allowed to differ between checkpoints when only the
    # validation sampler implementation/config changed (e.g., DDPM <-> DDIM).
    """Lightning module that trains and samples conditional pixel diffusion."""
    _SAMPLER_STATE_PREFIXES: tuple[str, ...] = ("val_sampler.",)
    _SUPPORTED_OUTPUT_FIELDS: tuple[str, ...] = ("temperature", "salinity")

    def __init__(
        self,
        datamodule: pl.LightningDataModule | None = None,
        generated_channels: int = 1,
        condition_channels: int = 1,
        output_fields: tuple[str, ...] | list[str] | None = None,
        variable_scenario: str | None = None,
        condition_mask_channels: int = 1,
        condition_include_eo: bool = False,
        condition_eo_channels: int = 1,
        condition_use_valid_mask: bool = True,
        condition_use_land_mask: bool = False,
        clamp_known_pixels: bool = True,
        mask_loss_with_valid_pixels: bool = False,
        coastal_loss_enabled: bool = False,
        coastal_loss_radius_px: int = 5,
        coastal_loss_weight: float = 3.0,
        coastal_loss_ramp: str = "linear",
        parameterization: str = "epsilon",
        num_timesteps: int = 1000,
        noise_schedule: str = "linear",
        noise_beta_start: float = 1e-4,
        noise_beta_end: float = 2e-2,
        unet_dim: int = 64,
        unet_dim_mults: tuple[int, ...] = (1, 2, 4, 8),
        unet_with_time_emb: bool = True,
        unet_output_mean_scale: bool = False,
        unet_residual: bool = False,
        coord_conditioning_enabled: bool = False,
        coord_encoding: str = "unit_sphere",
        date_conditioning_enabled: bool = False,
        date_encoding: str = "day_of_year_sincos",
        coord_embed_dim: int | None = None,
        batch_size: int = 1,
        lr: float = 1e-3,
        lr_scheduler_enabled: bool = False,
        lr_scheduler_monitor: str = "val/loss_ckpt",
        lr_scheduler_interval: str = "epoch",
        lr_scheduler_mode: str = "min",
        lr_scheduler_factor: float = 0.5,
        lr_scheduler_patience: int = 10,
        lr_scheduler_threshold: float = 1e-4,
        lr_scheduler_threshold_mode: str = "rel",
        lr_scheduler_cooldown: int = 0,
        lr_scheduler_min_lr: float = 0.0,
        lr_scheduler_eps: float = 1e-8,
        lr_warmup_enabled: bool = True,
        lr_warmup_steps: int = 1000,
        lr_warmup_start_ratio: float = 0.1,
        val_inference_sampler: str = "ddpm",
        val_ddim_num_timesteps: int = 200,
        val_ddim_eta: float = 0.0,
        val_ddim_temperature: float = 1.0,
        log_intermediates: bool = True,
        ambient_occlusion_enabled: bool = False,
        ambient_further_drop_prob: float = 0.1,
        ambient_apply_to_noisy_branch: bool = True,
        ambient_shared_spatial_mask: bool = True,
        ambient_min_kept_observed_pixels: int = 1,
        ambient_require_x0_parameterization: bool = True,
        skip_full_reconstruction_in_sanity_check: bool = True,
        full_reconstruction_logging_enabled: bool = True,
        max_full_reconstruction_samples: int = 5,
        postprocess_gaussian_blur_enabled: bool = False,
        postprocess_gaussian_blur_sigma: float = 0.35,
        postprocess_gaussian_blur_kernel_size: int = 3,
        model_summary_input_size: int = 128,
        wandb_verbose: bool = True,
        log_stats_every_n_steps: int = 1,
        log_images_every_n_steps: int = 200,
        losses_config: dict[str, Any] | None = None,
        condition_per_depth_valid_mask: bool = False,
        condition_use_wet_mask: bool = False,
        mask_diffusion_with_wet_mask: bool = False,
        climatology_residual: bool = False,
    ) -> None:
        """Initialize PixelDiffusionConditional with configured parameters.

        Args:
            datamodule (pl.LightningDataModule | None): Input value.
            generated_channels (int): Input value.
            condition_channels (int): Input value.
            output_fields (tuple[str, ...] | list[str] | None): Output variables to
                train/predict. Defaults to temperature only.
            variable_scenario (str | None): Scenario label embedded in checkpoints.
            condition_mask_channels (int): Mask tensor controlling valid or known pixels.
            condition_include_eo (bool): Boolean flag controlling behavior.
            condition_eo_channels (int): Number of dense surface predictor channels.
            condition_use_valid_mask (bool): Mask tensor controlling valid or known pixels.
            condition_use_land_mask (bool): Include GLORYS spatial support as conditioning.
            clamp_known_pixels (bool): Boolean flag controlling behavior.
            mask_loss_with_valid_pixels (bool): Mask tensor controlling valid or known pixels.
            coastal_loss_enabled (bool): Increase supervised ocean-pixel loss near land.
            coastal_loss_radius_px (int): Pixel radius around land to upweight.
            coastal_loss_weight (float): Maximum land-adjacent loss weight.
            coastal_loss_ramp (str): Distance falloff mode for coastal weights.
            parameterization (str): Input value.
            num_timesteps (int): Step or timestep value.
            noise_schedule (str): Input value.
            noise_beta_start (float): Input value.
            noise_beta_end (float): Input value.
            unet_dim (int): Input value.
            unet_dim_mults (tuple[int, ...]): Input value.
            unet_with_time_emb (bool): Boolean flag controlling behavior.
            unet_output_mean_scale (bool): Boolean flag controlling behavior.
            unet_residual (bool): Boolean flag controlling behavior.
            coord_conditioning_enabled (bool): Boolean flag controlling behavior.
            coord_encoding (str): Input value.
            date_conditioning_enabled (bool): Boolean flag controlling behavior.
            date_encoding (str): Input value.
            coord_embed_dim (int | None): Input value.
            batch_size (int): Size/count parameter.
            lr (float): Input value.
            lr_scheduler_enabled (bool): Boolean flag controlling behavior.
            lr_scheduler_monitor (str): Input value.
            lr_scheduler_interval (str): Scheduler cadence, "step" or "epoch".
            lr_scheduler_mode (str): Input value.
            lr_scheduler_factor (float): Input value.
            lr_scheduler_patience (int): Input value.
            lr_scheduler_threshold (float): Input value.
            lr_scheduler_threshold_mode (str): Input value.
            lr_scheduler_cooldown (int): Input value.
            lr_scheduler_min_lr (float): Input value.
            lr_scheduler_eps (float): Input value.
            lr_warmup_enabled (bool): Boolean flag controlling behavior.
            lr_warmup_steps (int): Step or timestep value.
            lr_warmup_start_ratio (float): Input value.
            val_inference_sampler (str): Input value.
            val_ddim_num_timesteps (int): Input value.
            val_ddim_eta (float): Input value.
            val_ddim_temperature (float): Scale for DDIM initial and step noise.
            log_intermediates (bool): Boolean flag controlling behavior.
            ambient_occlusion_enabled (bool): Boolean flag controlling behavior.
            ambient_further_drop_prob (float): Input value.
            ambient_apply_to_noisy_branch (bool): Boolean flag controlling behavior.
            ambient_shared_spatial_mask (bool): Boolean flag controlling behavior.
            ambient_min_kept_observed_pixels (int): Input value.
            ambient_require_x0_parameterization (bool): Boolean flag controlling behavior.
            skip_full_reconstruction_in_sanity_check (bool): Boolean flag controlling behavior.
            max_full_reconstruction_samples (int): Input value.
            postprocess_gaussian_blur_enabled (bool): Boolean flag controlling behavior.
            postprocess_gaussian_blur_sigma (float): Input value.
            postprocess_gaussian_blur_kernel_size (int): Input value.
            model_summary_input_size (int): Spatial size used for Lightning FLOP summary.
            wandb_verbose (bool): Boolean flag controlling behavior.
            log_stats_every_n_steps (int): Step or timestep value.
            log_images_every_n_steps (int): Step or timestep value.
            losses_config (dict[str, Any] | None): Optional auxiliary loss config.
            condition_per_depth_valid_mask (bool): Preserve each depth's observation support.
            condition_use_wet_mask (bool): Condition on depth-specific physical ocean support.
            mask_diffusion_with_wet_mask (bool): Keep dry diffusion cells fixed at zero.
            climatology_residual (bool): Diffuse departures from a training-only background.

        Returns:
            None: No value is returned.
        """
        pl.LightningModule.__init__(self)
        normalized_output_fields = self._normalize_output_fields(output_fields)
        variable_scenario = self._normalize_variable_scenario(
            variable_scenario,
            normalized_output_fields,
        )
        self.save_hyperparameters(ignore=["datamodule", "autoencoder"])
        # Lightning hparam inference can be empty for this large constructor,
        # so persist the scenario key explicitly for checkpoint validation.
        self.hparams["variable_scenario"] = variable_scenario

        self.datamodule = datamodule
        # Hash large immutable artifacts once per model, not once per checkpoint.
        self._dataset_artifact_identity_cache: dict[str, Any] | None = None
        self.lr = lr
        self.batch_size = batch_size
        self.lr_scheduler_enabled = bool(lr_scheduler_enabled)
        self.lr_scheduler_monitor = str(lr_scheduler_monitor)
        self.lr_scheduler_interval = str(lr_scheduler_interval).strip().lower()
        if self.lr_scheduler_interval.endswith("s"):
            # Accept the human-readable config spellings "steps" and "epochs".
            self.lr_scheduler_interval = self.lr_scheduler_interval[:-1]
        if self.lr_scheduler_interval not in {"step", "epoch"}:
            raise ValueError('lr_scheduler_interval must be "step" or "epoch".')
        self.lr_scheduler_mode = str(lr_scheduler_mode)
        self.lr_scheduler_factor = float(lr_scheduler_factor)
        self.lr_scheduler_patience = int(lr_scheduler_patience)
        self.lr_scheduler_threshold = float(lr_scheduler_threshold)
        self.lr_scheduler_threshold_mode = str(lr_scheduler_threshold_mode)
        self.lr_scheduler_cooldown = int(lr_scheduler_cooldown)
        self.lr_scheduler_min_lr = float(lr_scheduler_min_lr)
        self.lr_scheduler_eps = float(lr_scheduler_eps)
        self.lr_warmup_enabled = bool(lr_warmup_enabled)
        self.lr_warmup_steps = int(lr_warmup_steps)
        if self.lr_warmup_steps < 0:
            raise ValueError("lr_warmup_steps must be >= 0.")
        self.lr_warmup_start_ratio = float(lr_warmup_start_ratio)
        if not 0.0 <= self.lr_warmup_start_ratio <= 1.0:
            raise ValueError("lr_warmup_start_ratio must be in [0.0, 1.0].")
        self.val_inference_sampler = str(val_inference_sampler).strip().lower()
        self.val_ddim_num_timesteps = max(1, int(val_ddim_num_timesteps))
        self.val_ddim_eta = float(val_ddim_eta)
        self.val_ddim_temperature = float(val_ddim_temperature)
        if self.val_ddim_temperature < 0.0:
            raise ValueError("val_ddim_temperature must be >= 0.0.")
        self.log_intermediates = bool(log_intermediates)
        self.ambient_occlusion_enabled = bool(ambient_occlusion_enabled)
        self.ambient_further_drop_prob = float(ambient_further_drop_prob)
        if not 0.0 <= self.ambient_further_drop_prob <= 1.0:
            raise ValueError("ambient_further_drop_prob must be in [0.0, 1.0].")
        self.ambient_apply_to_noisy_branch = bool(ambient_apply_to_noisy_branch)
        self.ambient_shared_spatial_mask = bool(ambient_shared_spatial_mask)
        self.ambient_min_kept_observed_pixels = max(
            0, int(ambient_min_kept_observed_pixels)
        )
        self.ambient_require_x0_parameterization = bool(
            ambient_require_x0_parameterization
        )
        self.skip_full_reconstruction_in_sanity_check = bool(
            skip_full_reconstruction_in_sanity_check
        )
        self.full_reconstruction_logging_enabled = bool(
            full_reconstruction_logging_enabled
        )
        self.max_full_reconstruction_samples = max(
            1, int(max_full_reconstruction_samples)
        )
        self.postprocess_gaussian_blur_enabled = bool(postprocess_gaussian_blur_enabled)
        self.postprocess_gaussian_blur_sigma = max(
            0.0, float(postprocess_gaussian_blur_sigma)
        )
        kernel_size = int(postprocess_gaussian_blur_kernel_size)
        if kernel_size < 1:
            kernel_size = 1
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.postprocess_gaussian_blur_kernel_size = kernel_size
        self.condition_mask_channels = int(max(0, condition_mask_channels))
        self.condition_include_eo = bool(condition_include_eo)
        self.condition_eo_channels = (
            max(1, int(condition_eo_channels)) if self.condition_include_eo else 0
        )
        self.condition_use_valid_mask = bool(condition_use_valid_mask)
        self.condition_use_land_mask = bool(condition_use_land_mask)
        self.condition_per_depth_valid_mask = bool(condition_per_depth_valid_mask)
        self.condition_use_wet_mask = bool(condition_use_wet_mask)
        self.mask_diffusion_with_wet_mask = bool(mask_diffusion_with_wet_mask)
        self.climatology_residual = bool(climatology_residual)
        if self.condition_per_depth_valid_mask and (
            not self.condition_use_valid_mask
            or self.condition_mask_channels != generated_channels
        ):
            raise ValueError(
                "Per-depth observation masks require one mask per output channel."
            )
        self.clamp_known_pixels = bool(clamp_known_pixels)
        self.mask_loss_with_valid_pixels = bool(mask_loss_with_valid_pixels)
        if self.mask_diffusion_with_wet_mask and not self.mask_loss_with_valid_pixels:
            raise ValueError(
                "Wet-domain diffusion requires the existing valid-pixel loss mask."
            )
        self.coastal_loss_enabled = bool(coastal_loss_enabled)
        self.coastal_loss_radius_px = int(coastal_loss_radius_px)
        if self.coastal_loss_radius_px < 0:
            raise ValueError("coastal_loss.radius_px must be >= 0.")
        self.coastal_loss_weight = float(coastal_loss_weight)
        if self.coastal_loss_weight < 1.0:
            raise ValueError("coastal_loss.weight must be >= 1.0.")
        self.coastal_loss_ramp = str(coastal_loss_ramp).strip().lower()
        if self.coastal_loss_ramp != "linear":
            raise ValueError("coastal_loss.ramp currently supports only 'linear'.")
        self.output_fields = normalized_output_fields
        self.variable_scenario = variable_scenario
        self.predicts_salinity = "salinity" in self.output_fields
        self.ocean_loss = AmbientOceanLoss(losses_config)
        if len(self.output_fields) > 1 and self.ocean_loss.any_extra_enabled():
            raise ValueError(
                "model.losses auxiliary terms require separate scalar-field training. "
                "Disable them for joint output or train temperature/salinity separately."
            )
        self.wandb_verbose = wandb_verbose
        self.log_stats_every_n_steps = max(1, int(log_stats_every_n_steps))
        self.log_images_every_n_steps = max(1, int(log_images_every_n_steps))
        self._warned_known_pixel_mismatch = False

        # Conditional diffusion predicts y while conditioned on x (and optional mask channels).
        self.model = DenoisingDiffusionConditionalProcess(
            generated_channels=generated_channels,
            condition_channels=condition_channels,
            parameterization=parameterization,
            num_timesteps=num_timesteps,
            schedule=noise_schedule,
            beta_start=noise_beta_start,
            beta_end=noise_beta_end,
            unet_dim=unet_dim,
            unet_dim_mults=unet_dim_mults,
            unet_with_time_emb=unet_with_time_emb,
            unet_output_mean_scale=unet_output_mean_scale,
            unet_residual=unet_residual,
            coord_conditioning_enabled=coord_conditioning_enabled,
            coord_encoding=coord_encoding,
            date_conditioning_enabled=date_conditioning_enabled,
            date_encoding=date_encoding,
            coord_embed_dim=coord_embed_dim,
        )
        if (
            self.ambient_occlusion_enabled
            and self.ambient_require_x0_parameterization
            and str(getattr(self.model, "parameterization", "epsilon")) != "x0"
        ):
            raise ValueError(
                "ambient_occlusion.enabled=true requires model.parameterization='x0' "
                "when ambient_occlusion.require_x0_parameterization=true."
            )
        train_betas = self.model.forward_process.betas.detach().clone()
        self.val_sampler = self._build_validation_sampler(train_betas)
        self.example_input_array = self._build_model_summary_input(
            train_betas=train_betas,
            input_size=model_summary_input_size,
        )
        # Cached validation mini-batch used for one validation-end full
        # reverse-diffusion reconstruction pass.
        self._cached_val_example: dict[str, Any] | None = None
        self._validation_en4_error_sums: dict[str, np.ndarray] | None = None
        self._validation_en4_error_counts: np.ndarray | None = None
        self._logged_schedule_profile_in_sanity = False

    @classmethod
    def from_config(
        cls,
        model_config_path: str | None = None,
        data_config_path: str | None = None,
        training_config_path: str | None = None,
        datamodule: pl.LightningDataModule | None = None,
    ) -> "PixelDiffusionConditional":
        """Compute from config and return the result.

        Args:
            model_config_path (str): Path to an input or output file.
            data_config_path (str): Path to an input or output file.
            training_config_path (str): Path to an input or output file.
            datamodule (pl.LightningDataModule | None): Input value.

        Returns:
            'PixelDiffusionConditional': Computed output value.
        """
        if (
            model_config_path is None
            or data_config_path is None
            or training_config_path is None
        ):
            bundle = load_pixel_training_config(
                runtime_config_dir=Path(tempfile.mkdtemp(prefix="depthdif_model_cfg_")),
                write_snapshots=False,
            )
            model_config_path = bundle.effective_model_config_path
            data_config_path = bundle.effective_data_config_path
            training_config_path = bundle.effective_training_config_path

        model_cfg = cls._load_yaml(model_config_path)
        data_cfg = cls._load_yaml(data_config_path)
        training_cfg = cls._load_yaml(training_config_path)

        m = model_cfg.get("model", {})
        t = training_cfg.get("training", model_cfg.get("training", {}))
        noise_cfg = t.get("noise", {})
        w = training_cfg.get("wandb", model_cfg.get("wandb", {}))
        d = training_cfg.get("dataloader", data_cfg.get("dataloader", {}))
        scheduler_cfg = training_cfg.get("scheduler", data_cfg.get("scheduler", {}))
        plateau_cfg = scheduler_cfg.get(
            "reduce_on_plateau",
            scheduler_cfg.get("reduce_lr_on_plateau", {}),
        )
        plateau_interval = str(plateau_cfg.get("interval", "epoch"))
        warmup_cfg = scheduler_cfg.get("warmup", {})
        val_sampling_cfg = t.get("validation_sampling", {})
        coord_cfg = m.get("coord_conditioning", {})
        ambient_cfg = m.get("ambient_occlusion", {})
        coastal_cfg = m.get("coastal_loss", {})
        postprocess_cfg = m.get("post_process", m.get("post-process", {}))
        gaussian_blur_cfg = postprocess_cfg.get("gaussian_blur", {})
        unet_kwargs = cls._parse_unet_config(m)
        coord_embed_dim = coord_cfg.get("embed_dim", None)
        if coord_embed_dim is not None:
            coord_embed_dim = int(coord_embed_dim)

        return cls(
            datamodule=datamodule,
            generated_channels=int(m.get("generated_channels", 1)),
            condition_channels=int(m.get("condition_channels", m.get("bands", 1))),
            output_fields=m.get("output_fields", None),
            variable_scenario=m.get("scenario", None),
            condition_mask_channels=int(m.get("condition_mask_channels", 1)),
            condition_include_eo=bool(m.get("condition_include_eo", False)),
            condition_eo_channels=int(m.get("condition_eo_channels", 1)),
            condition_use_valid_mask=bool(m.get("condition_use_valid_mask", True)),
            condition_use_land_mask=bool(m.get("condition_use_land_mask", False)),
            condition_per_depth_valid_mask=bool(
                m.get("condition_per_depth_valid_mask", False)
            ),
            condition_use_wet_mask=bool(m.get("condition_use_wet_mask", False)),
            mask_diffusion_with_wet_mask=bool(
                m.get("mask_diffusion_with_wet_mask", False)
            ),
            climatology_residual=bool(m.get("climatology_residual", False)),
            clamp_known_pixels=bool(m.get("clamp_known_pixels", True)),
            mask_loss_with_valid_pixels=bool(
                m.get("mask_loss_with_valid_pixels", False)
            ),
            coastal_loss_enabled=bool(coastal_cfg.get("enabled", False)),
            coastal_loss_radius_px=int(coastal_cfg.get("radius_px", 5)),
            coastal_loss_weight=float(coastal_cfg.get("weight", 3.0)),
            coastal_loss_ramp=str(coastal_cfg.get("ramp", "linear")),
            parameterization=str(m.get("parameterization", "epsilon")),
            num_timesteps=int(
                noise_cfg.get("num_timesteps", m.get("num_timesteps", 1000))
            ),
            noise_schedule=str(
                noise_cfg.get("schedule", m.get("noise_schedule", "linear"))
            ),
            noise_beta_start=float(
                noise_cfg.get("beta_start", m.get("noise_beta_start", 1e-4))
            ),
            noise_beta_end=float(
                noise_cfg.get("beta_end", m.get("noise_beta_end", 2e-2))
            ),
            **unet_kwargs,
            coord_conditioning_enabled=bool(coord_cfg.get("enabled", False)),
            coord_encoding=str(coord_cfg.get("encoding", "unit_sphere")),
            date_conditioning_enabled=bool(coord_cfg.get("include_date", False)),
            date_encoding=str(coord_cfg.get("date_encoding", "day_of_year_sincos")),
            coord_embed_dim=coord_embed_dim,
            batch_size=int(t.get("batch_size", d.get("batch_size", 1))),
            lr=float(t.get("lr", 1e-3)),
            lr_scheduler_enabled=bool(plateau_cfg.get("enabled", False)),
            lr_scheduler_monitor=str(plateau_cfg.get("monitor", "val/loss_ckpt")),
            lr_scheduler_interval=plateau_interval,
            lr_scheduler_mode=str(plateau_cfg.get("mode", "min")),
            lr_scheduler_factor=float(plateau_cfg.get("factor", 0.5)),
            lr_scheduler_patience=int(plateau_cfg.get("patience", 10)),
            lr_scheduler_threshold=float(plateau_cfg.get("threshold", 1e-4)),
            lr_scheduler_threshold_mode=str(plateau_cfg.get("threshold_mode", "rel")),
            lr_scheduler_cooldown=int(plateau_cfg.get("cooldown", 0)),
            lr_scheduler_min_lr=float(plateau_cfg.get("min_lr", 0.0)),
            lr_scheduler_eps=float(plateau_cfg.get("eps", 1e-8)),
            lr_warmup_enabled=bool(warmup_cfg.get("enabled", True)),
            lr_warmup_steps=int(warmup_cfg.get("steps", 1000)),
            lr_warmup_start_ratio=float(warmup_cfg.get("start_ratio", 0.1)),
            val_inference_sampler=str(val_sampling_cfg.get("sampler", "ddpm")),
            val_ddim_num_timesteps=int(val_sampling_cfg.get("ddim_num_timesteps", 200)),
            val_ddim_eta=float(val_sampling_cfg.get("ddim_eta", 0.0)),
            val_ddim_temperature=float(val_sampling_cfg.get("ddim_temperature", 1.0)),
            log_intermediates=bool(
                val_sampling_cfg.get(
                    "log_intermediates", m.get("log_intermediates", True)
                )
            ),
            ambient_occlusion_enabled=bool(ambient_cfg.get("enabled", False)),
            ambient_further_drop_prob=float(ambient_cfg.get("further_drop_prob", 0.1)),
            ambient_apply_to_noisy_branch=bool(
                ambient_cfg.get("apply_to_noisy_branch", True)
            ),
            ambient_shared_spatial_mask=bool(
                ambient_cfg.get("shared_spatial_mask", True)
            ),
            ambient_min_kept_observed_pixels=int(
                ambient_cfg.get("min_kept_observed_pixels", 1)
            ),
            ambient_require_x0_parameterization=bool(
                ambient_cfg.get("require_x0_parameterization", True)
            ),
            skip_full_reconstruction_in_sanity_check=bool(
                val_sampling_cfg.get("skip_full_reconstruction_in_sanity_check", True)
            ),
            full_reconstruction_logging_enabled=bool(
                val_sampling_cfg.get("full_reconstruction_logging_enabled", True)
            ),
            max_full_reconstruction_samples=int(
                val_sampling_cfg.get("max_full_reconstruction_samples", 5)
            ),
            postprocess_gaussian_blur_enabled=bool(
                gaussian_blur_cfg.get("enabled", False)
            ),
            postprocess_gaussian_blur_sigma=float(gaussian_blur_cfg.get("sigma", 0.35)),
            postprocess_gaussian_blur_kernel_size=int(
                gaussian_blur_cfg.get("kernel_size", 3)
            ),
            model_summary_input_size=int(
                data_cfg.get("dataset", {}).get("grid", {}).get("tile_size", 128)
            ),
            wandb_verbose=bool(w.get("verbose", True)),
            log_stats_every_n_steps=int(w.get("log_stats_every_n_steps", 1)),
            log_images_every_n_steps=int(w.get("log_images_every_n_steps", 200)),
            losses_config=m.get("losses", {}),
        )

    @staticmethod
    def _load_yaml(path: str) -> dict[str, Any]:
        """Load and return yaml data.

        Args:
            path (str): Path to an input or output file.

        Returns:
            dict[str, Any]: Dictionary containing computed outputs.
        """
        with resolve_config_path(path).open("r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @classmethod
    def _normalize_output_fields(
        cls, output_fields: tuple[str, ...] | list[str] | str | None
    ) -> tuple[str, ...]:
        """Normalize and validate the configured model output variables."""
        if output_fields is None:
            fields = ("temperature",)
        elif isinstance(output_fields, str):
            fields = (output_fields,)
        else:
            fields = tuple(str(field) for field in output_fields)

        if not fields:
            raise ValueError("model.output_fields must contain at least one field.")
        unsupported = [
            field for field in fields if field not in cls._SUPPORTED_OUTPUT_FIELDS
        ]
        if unsupported:
            raise ValueError(
                "Unsupported model.output_fields values: "
                f"{unsupported}. Supported values are {cls._SUPPORTED_OUTPUT_FIELDS}."
            )
        if len(set(fields)) != len(fields):
            raise ValueError("model.output_fields cannot contain duplicates.")
        if fields not in (("temperature",), ("salinity",), ("temperature", "salinity")):
            raise ValueError(
                "model.output_fields currently supports only [temperature], "
                "[salinity], or [temperature, salinity]."
            )
        return fields

    @staticmethod
    def _scenario_from_output_fields(output_fields: tuple[str, ...]) -> str:
        """Return the scenario name implied by normalized output fields."""
        if output_fields == ("temperature",):
            return "temperature"
        if output_fields == ("salinity",):
            return "salinity"
        if output_fields == ("temperature", "salinity"):
            return "joint"
        raise ValueError(
            "Cannot infer variable scenario from model.output_fields="
            f"{list(output_fields)}."
        )

    @classmethod
    def _normalize_variable_scenario(
        cls,
        variable_scenario: str | None,
        output_fields: tuple[str, ...],
    ) -> str:
        """Normalize and validate the checkpoint scenario label."""
        expected = cls._scenario_from_output_fields(output_fields)
        if variable_scenario is None or variable_scenario is False:
            return expected
        scenario = str(variable_scenario).strip().lower()
        if not scenario:
            return expected
        if scenario not in {"temperature", "salinity", "joint"}:
            raise ValueError(
                "model.scenario must be one of: temperature, salinity, joint "
                f"(got {variable_scenario!r})."
            )
        if scenario != expected:
            raise ValueError(
                "model.scenario does not match model.output_fields: "
                f"scenario={scenario!r}, output_fields={list(output_fields)}."
            )
        return scenario

    @staticmethod
    def _normalize_checkpoint_variable_scenario(value: Any) -> str | None:
        """Normalize optional checkpoint scenario metadata."""
        if value is None or value is False:
            return None
        scenario = str(value).strip().lower()
        return scenario or None

    @classmethod
    def _checkpoint_variable_scenario(cls, checkpoint: dict[str, Any]) -> str | None:
        """Read scenario metadata from top-level checkpoint or Lightning hparams."""
        scenario = cls._normalize_checkpoint_variable_scenario(
            checkpoint.get("variable_scenario")
        )
        if scenario is not None:
            return scenario

        hparams = checkpoint.get("hyper_parameters")
        if isinstance(hparams, dict):
            return cls._normalize_checkpoint_variable_scenario(
                hparams.get("variable_scenario")
            )
        return None

    def _validate_checkpoint_variable_scenario(
        self, checkpoint: dict[str, Any]
    ) -> None:
        """Validate checkpoint metadata against this model scenario."""
        checkpoint_scenario = self._checkpoint_variable_scenario(checkpoint)
        if checkpoint_scenario is None:
            warnings.warn(
                "Checkpoint does not contain variable_scenario metadata; "
                "loading legacy checkpoint without scenario validation.",
                stacklevel=2,
            )
            return
        if checkpoint_scenario != self.variable_scenario:
            raise ValueError(
                "Checkpoint variable_scenario mismatch: "
                f"checkpoint has {checkpoint_scenario!r}, "
                f"model expects {self.variable_scenario!r}. "
                "Use the checkpoint trained for the selected scenario."
            )

    @staticmethod
    def _sha256_file(path: str | Path) -> str:
        """Return an artifact digest without loading the full file into memory."""
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _artifact_identity(artifact: Any) -> dict[str, Any]:
        """Build stable identity metadata for a validated dataset artifact."""
        path = Path(artifact.path)
        metadata = getattr(artifact, "metadata", {})
        identity: dict[str, Any] = {
            "sha256": PixelDiffusionConditional._sha256_file(path)
        }
        depth_axis = getattr(artifact, "depth_axis_m", None)
        if depth_axis is not None:
            identity["depth_axis_m"] = [float(value) for value in depth_axis]
        if isinstance(metadata, dict) and isinstance(metadata.get("grid"), dict):
            identity["grid"] = dict(metadata["grid"])
        grid = getattr(artifact, "grid", None)
        if "grid" not in identity and isinstance(grid, dict):
            identity["grid"] = dict(grid)
        return identity

    def _attached_dataset_artifact_identity(self) -> dict[str, Any] | None:
        """Read provenance from the concrete dataset attached to this model.

        Dataset construction already validates artifact shapes and provenance. This
        method records the exact loaded files, rather than trusting config paths.
        """
        if self._dataset_artifact_identity_cache is not None:
            return dict(self._dataset_artifact_identity_cache)
        datamodule = self.datamodule
        if datamodule is None:
            return None
        datasets: list[Any] = []
        for name in ("train_dataset", "dataset", "val_dataset"):
            dataset = getattr(datamodule, name, None)
            visited: set[int] = set()
            while dataset is not None and id(dataset) not in visited:
                visited.add(id(dataset))
                datasets.append(dataset)
                dataset = getattr(dataset, "dataset", None)
        identities: list[dict[str, Any]] = []
        for dataset in datasets:
            identity: dict[str, Any] = {}
            climatology = getattr(dataset, "climatology", None)
            if climatology is not None:
                identity["climatology"] = self._artifact_identity(climatology)
            target_bias = getattr(dataset, "target_bias", None)
            if target_bias is not None:
                identity["target_bias"] = self._artifact_identity(target_bias)
            if identity:
                identities.append(identity)
        if not identities:
            return None
        first = identities[0]
        if any(identity != first for identity in identities[1:]):
            raise ValueError(
                "Attached train/validation datasets use different artifact identities."
            )
        self._dataset_artifact_identity_cache = dict(first)
        return dict(first)

    def validate_checkpoint_artifact_identity(self, checkpoint: dict[str, Any]) -> None:
        """Reject a checkpoint when its loaded artifacts differ from this dataset."""
        expected = checkpoint.get("dataset_artifact_identity")
        actual = self._attached_dataset_artifact_identity()
        if expected is None:
            if actual is not None:
                warnings.warn(
                    "Checkpoint does not contain dataset artifact identity metadata; "
                    "loading without climatology/target-bias identity validation.",
                    stacklevel=2,
                )
            return
        if not isinstance(expected, dict):
            raise ValueError("Checkpoint dataset_artifact_identity must be a mapping.")
        if actual is not None and expected != actual:
            raise ValueError(
                "Checkpoint dataset artifact identity does not match the attached dataset."
            )

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Embed scenario and loaded-artifact provenance in Lightning checkpoints."""
        checkpoint["variable_scenario"] = self.variable_scenario
        artifact_identity = self._attached_dataset_artifact_identity()
        if artifact_identity is not None:
            checkpoint["dataset_artifact_identity"] = artifact_identity

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Validate scenario and artifacts before Lightning restores weights."""
        self._validate_checkpoint_variable_scenario(checkpoint)
        self.validate_checkpoint_artifact_identity(checkpoint)

    @staticmethod
    def _parse_unet_dim_mults(value: Any) -> tuple[int, ...]:
        """Helper that computes parse unet dim mults.

        Args:
            value (Any): Input value.

        Returns:
            tuple[int, ...]: Tuple containing computed outputs.
        """
        if isinstance(value, str):
            parts = [p.strip() for p in value.split(",") if p.strip()]
            value = parts if parts else [1, 2, 4, 8]
        elif isinstance(value, (int, float)):
            value = [int(value)]
        elif not isinstance(value, (list, tuple)):
            value = [1, 2, 4, 8]

        dim_mults = tuple(int(v) for v in value)
        if len(dim_mults) == 0:
            dim_mults = (1, 2, 4, 8)
        return dim_mults

    @classmethod
    def _parse_unet_config(cls, model_section: dict[str, Any]) -> dict[str, Any]:
        """Helper that computes parse unet config.

        Args:
            model_section (dict[str, Any]): Input value.

        Returns:
            dict[str, Any]: Dictionary containing computed outputs.
        """
        unet = model_section.get("unet", {})
        return {
            "unet_dim": int(unet.get("dim", 64)),
            "unet_dim_mults": cls._parse_unet_dim_mults(
                unet.get("dim_mults", [1, 2, 4, 8])
            ),
            "unet_with_time_emb": bool(unet.get("with_time_emb", True)),
            "unet_output_mean_scale": bool(unet.get("output_mean_scale", False)),
            "unet_residual": bool(unet.get("residual", False)),
        }

    def input_T(self, value: torch.Tensor) -> torch.Tensor:
        # Dataset already provides standardized temperatures (z-score), so keep identity here.
        # This avoids a second normalization pass and preserves the training target distribution.
        """Compute input T and return the result.

        Args:
            value (torch.Tensor): Tensor input for the computation.

        Returns:
            torch.Tensor: Tensor output produced by this call.
        """
        return value

    def output_T(self, value: torch.Tensor) -> torch.Tensor:
        # Return samples in the same standardized space used by the dataset.
        """Compute output T and return the result.

        Args:
            value (torch.Tensor): Tensor input for the computation.

        Returns:
            torch.Tensor: Tensor output produced by this call.
        """
        return value

    @staticmethod
    def _should_sync_dist() -> bool:
        """Return whether distributed logging can synchronize metrics."""
        return torch.distributed.is_available() and torch.distributed.is_initialized()

    def _log_common_batch_stats(
        self,
        tensor: torch.Tensor,
        prefix: str,
        batch_size: int | None = None,
        *,
        on_step: bool = True,
        on_epoch: bool = False,
    ) -> None:
        """Helper that computes log common batch stats.

        Args:
            tensor (torch.Tensor): Tensor input for the computation.
            prefix (str): Input value.
            batch_size (int | None): Size/count parameter.
            on_step (bool): Step or timestep value.
            on_epoch (bool): Boolean flag controlling behavior.

        Returns:
            None: No value is returned.
        """
        if not self.wandb_verbose:
            return
        if self.global_step % self.log_stats_every_n_steps != 0:
            return
        sync_dist = self._should_sync_dist() if on_epoch else False

        mean_v, std_v, min_v, max_v = self._finite_tensor_summary(tensor)

        self.log(
            f"stats/{prefix}_batch_mean",
            mean_v,
            on_step=on_step,
            on_epoch=on_epoch,
            logger=True,
            sync_dist=sync_dist,
            batch_size=batch_size,
        )
        self.log(
            f"stats/{prefix}_batch_std",
            std_v,
            on_step=on_step,
            on_epoch=on_epoch,
            logger=True,
            sync_dist=sync_dist,
            batch_size=batch_size,
        )
        self.log(
            f"stats/{prefix}_batch_min",
            min_v,
            on_step=on_step,
            on_epoch=on_epoch,
            logger=True,
            sync_dist=sync_dist,
            batch_size=batch_size,
        )
        self.log(
            f"stats/{prefix}_batch_max",
            max_v,
            on_step=on_step,
            on_epoch=on_epoch,
            logger=True,
            sync_dist=sync_dist,
            batch_size=batch_size,
        )

    def _log_pre_diffusion_stats(
        self, tensor: torch.Tensor, prefix: str, batch_size: int | None = None
    ) -> None:
        """Helper that computes log pre diffusion stats.

        Args:
            tensor (torch.Tensor): Tensor input for the computation.
            prefix (str): Input value.
            batch_size (int | None): Size/count parameter.

        Returns:
            None: No value is returned.
        """
        if not self.wandb_verbose:
            return
        if self.global_step % self.log_stats_every_n_steps != 0:
            return
        sync_dist = self._should_sync_dist()

        self.log(
            f"pre_diffusion/{prefix}_mean",
            tensor.mean(),
            on_step=True,
            on_epoch=False,
            logger=True,
            sync_dist=sync_dist,
            batch_size=batch_size,
        )
        self.log(
            f"pre_diffusion/{prefix}_std",
            tensor.std(unbiased=False),
            on_step=True,
            on_epoch=False,
            logger=True,
            sync_dist=sync_dist,
            batch_size=batch_size,
        )

    def _maybe_log_wandb_images(
        self,
        batch: Any,
        output: torch.Tensor,
        prefix: str,
        *,
        use_minmax: bool = False,
    ) -> None:
        """Helper that computes maybe log wandb images.

        Args:
            batch (Any): Input value.
            output (torch.Tensor): Tensor input for the computation.
            prefix (str): Input value.
            use_minmax (bool): Boolean flag controlling behavior.

        Returns:
            None: No value is returned.
        """
        if not self.wandb_verbose:
            return
        if self.global_step % self.log_images_every_n_steps != 0:
            return
        if not hasattr(self.logger, "experiment"):
            return

        experiment = self.logger.experiment
        if not hasattr(experiment, "log"):
            return

        try:
            import wandb
        except Exception:
            return

        image = output[0].detach().float().squeeze(0)
        if use_minmax:
            image_np = self._minmax_stretch(image)
        else:
            image_np = image.cpu().numpy()
        # Quick qualitative sanity check (ground-truth sample, not reconstructed output).
        experiment.log({f"{prefix}/y_preview": wandb.Image(image_np)})

    @staticmethod
    def _minmax_stretch(
        image: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        nodata_value: float | None = 0.0,
    ) -> np.ndarray:
        """Helper that computes minmax stretch.

        Args:
            image (torch.Tensor): Tensor input for the computation.
            mask (torch.Tensor | None): Mask tensor controlling valid or known pixels.
            nodata_value (float | None): Input value.

        Returns:
            np.ndarray: Computed output value.
        """
        image = image.detach().float()
        image = torch.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        # image = temperature_normalize(mode="denorm", tensor=image)
        stretched = minmax_stretch(image, mask=mask, nodata_value=nodata_value)
        return stretched.cpu().numpy().astype(np.float32)

    def train_dataloader(self) -> torch.utils.data.DataLoader[Any]:
        """Return the training dataloader from the attached datamodule."""
        if self.datamodule is None:
            raise RuntimeError("No datamodule was provided to the model.")
        return self.datamodule.train_dataloader()

    def val_dataloader(self) -> torch.utils.data.DataLoader[Any] | None:
        """Return the validation dataloader when one is attached."""
        if self.datamodule is None:
            return None
        return self.datamodule.val_dataloader()

    @staticmethod
    def _tensor_stats(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Helper that computes tensor stats.

        Args:
            tensor (torch.Tensor): Tensor input for the computation.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Tuple containing computed outputs.
        """
        finite = tensor[torch.isfinite(tensor)]
        if int(finite.numel()) <= 0:
            zero = torch.zeros((), device=tensor.device, dtype=tensor.dtype)
            return zero, zero, zero
        return finite.min(), finite.mean(), finite.std(unbiased=False)

    @staticmethod
    def _finite_tensor_summary(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return finite-only summary stats so NaN-masked outputs remain loggable."""
        finite = tensor[torch.isfinite(tensor)]
        if int(finite.numel()) <= 0:
            zero = torch.zeros((), device=tensor.device, dtype=tensor.dtype)
            return zero, zero, zero, zero
        return (
            finite.mean(),
            finite.std(unbiased=False),
            finite.min(),
            finite.max(),
        )

    def _build_validation_sampler(
        self, train_betas: torch.Tensor
    ) -> DDIM_Sampler | None:
        # Validation can use either:
        # - DDPM (full stochastic chain, faithful to training dynamics)
        # - DDIM (fewer deterministic/stochastic steps, faster previews).
        """Helper that computes build validation sampler.

        Args:
            train_betas (torch.Tensor): Tensor input for the computation.

        Returns:
            DDIM_Sampler | None: Computed output value.
        """
        if self.val_inference_sampler == "ddpm":
            return None
        if self.val_inference_sampler == "ddim":
            return DDIM_Sampler(
                num_timesteps=min(
                    self.val_ddim_num_timesteps, int(train_betas.numel())
                ),
                train_timesteps=int(train_betas.numel()),
                betas=train_betas,
                parameterization=str(self.model.parameterization),
                # Keep sampler in standardized-space domain; do not clamp to [-1, 1].
                clip_sample=False,
                eta=self.val_ddim_eta,
                temperature=self.val_ddim_temperature,
            )
        raise ValueError(
            "training.validation_sampling.sampler must be one of {'ddpm', 'ddim'} "
            f"(got '{self.val_inference_sampler}')."
        )

    def _build_model_summary_input(
        self, *, train_betas: torch.Tensor, input_size: int
    ) -> dict[str, Any]:
        """Build a one-step example input for Lightning's model/FLOP summary."""
        input_size = max(1, int(input_size))
        condition_channels = int(self.model.condition_channels)
        condition = torch.zeros(
            (1, condition_channels, input_size, input_size), dtype=torch.float32
        )
        sampler = DDIM_Sampler(
            num_timesteps=1,
            train_timesteps=int(train_betas.numel()),
            betas=train_betas,
            parameterization=str(self.model.parameterization),
            clip_sample=False,
            eta=0.0,
            temperature=0.0,
        )
        example: dict[str, Any] = {"condition": condition, "sampler": sampler}
        if self.mask_diffusion_with_wet_mask:
            example["wet_mask"] = torch.ones(
                (1, self.model.generated_channels, input_size, input_size),
                dtype=torch.bool,
            )
        if self.model.coord_conditioning_enabled:
            # Provide neutral coordinates so coordinate-conditioned models trace
            # the same denoiser path as a real batch.
            example["coords"] = torch.zeros((1, 2), dtype=torch.float32)
        if self.model.date_conditioning_enabled:
            example["date"] = torch.full((1,), 20240101, dtype=torch.long)
        return example

    @classmethod
    def _is_sampler_only_state_mismatch(
        cls,
        missing_keys: set[str],
        unexpected_keys: set[str],
    ) -> bool:
        # Accept fallback only when every mismatched key belongs to an
        # explicitly whitelisted sampler namespace.
        """Helper that computes is sampler only state mismatch.

        Args:
            missing_keys (set[str]): Input value.
            unexpected_keys (set[str]): Input value.

        Returns:
            bool: Computed scalar output.
        """
        mismatched_keys = missing_keys | unexpected_keys
        if not mismatched_keys:
            return False
        return all(
            any(key.startswith(prefix) for prefix in cls._SAMPLER_STATE_PREFIXES)
            for key in mismatched_keys
        )

    def load_state_dict(
        self, state_dict: dict[str, torch.Tensor], strict: bool = True
    ) -> Any:
        # Keep default PyTorch/Lightning behavior unless we can prove the
        # mismatch is sampler-only. This preserves strictness for all learned
        # weights and model architecture changes.
        """Load checkpoint weights into the current module.

        Args:
            state_dict (dict[str, torch.Tensor]): Tensor input for the computation.
            strict (bool): Boolean flag controlling behavior.

        Returns:
            Any: Computed output value.
        """
        if not strict:
            return super().load_state_dict(state_dict, strict=False)

        try:
            return super().load_state_dict(state_dict, strict=True)
        except RuntimeError:
            model_state_keys = set(self.state_dict().keys())
            checkpoint_state_keys = set(state_dict.keys())
            missing_keys = model_state_keys - checkpoint_state_keys
            unexpected_keys = checkpoint_state_keys - model_state_keys

            # Only tolerate key drift introduced by validation sampler switches.
            # Any non-sampler key mismatch still raises and blocks resume.
            if not self._is_sampler_only_state_mismatch(
                missing_keys=missing_keys,
                unexpected_keys=unexpected_keys,
            ):
                raise

            warnings.warn(
                "Sampler-only checkpoint mismatch detected; "
                "retrying load_state_dict with strict=False.",
                stacklevel=2,
            )
            return super().load_state_dict(state_dict, strict=False)

    def _prepare_condition_mask(
        self,
        valid_mask: torch.Tensor | None,
        *,
        batch_size: int,
        height: int,
        width: int,
    ) -> torch.Tensor | None:
        """Helper that computes prepare condition mask.

        Args:
            valid_mask (torch.Tensor | None): Mask tensor controlling valid or known pixels.
            batch_size (int): Size/count parameter.
            height (int): Size/count parameter.
            width (int): Size/count parameter.

        Returns:
            torch.Tensor | None: Tensor output produced by this call.
        """
        if not self.condition_use_valid_mask or self.condition_mask_channels <= 0:
            return None
        if valid_mask is None:
            raise RuntimeError(
                "condition_use_valid_mask=true requires batch['x_valid_mask']."
            )

        mask = valid_mask
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.ndim != 4:
            raise RuntimeError("valid_mask must be shaped as (B,C,H,W) or (B,H,W).")
        if int(mask.size(0)) != int(batch_size):
            raise RuntimeError("valid_mask batch size does not match x batch size.")
        if int(mask.size(-2)) != int(height) or int(mask.size(-1)) != int(width):
            raise RuntimeError("valid_mask spatial shape does not match x.")

        if int(mask.size(1)) == int(self.condition_mask_channels):
            return mask
        if int(mask.size(1)) == 1 and int(self.condition_mask_channels) > 1:
            return mask.expand(-1, int(self.condition_mask_channels), -1, -1)
        if int(self.condition_mask_channels) == 1 and int(mask.size(1)) > 1:
            return mask.amax(dim=1, keepdim=True)
        raise RuntimeError(
            "Could not match valid_mask channels to condition_mask_channels "
            f"(mask={int(mask.size(1))}, expected={int(self.condition_mask_channels)})."
        )

    def _prepare_land_condition_mask(
        self,
        land_mask: torch.Tensor | None,
        *,
        batch_size: int,
        height: int,
        width: int,
    ) -> torch.Tensor | None:
        """Return one GLORYS spatial-support condition channel when enabled."""
        if not self.condition_use_land_mask:
            return None
        if land_mask is None:
            raise RuntimeError(
                "condition_use_land_mask=true requires batch['land_mask']."
            )

        mask = land_mask
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.ndim != 4:
            raise RuntimeError("land_mask must be shaped as (B,C,H,W) or (B,H,W).")
        if int(mask.size(0)) != int(batch_size):
            raise RuntimeError("land_mask batch size does not match x batch size.")
        if int(mask.size(-2)) != int(height) or int(mask.size(-1)) != int(width):
            raise RuntimeError("land_mask spatial shape does not match x.")
        if int(mask.size(1)) != 1:
            # Condition on a single spatial domain channel even if a caller passes bands.
            mask = mask.amax(dim=1, keepdim=True)
        return mask

    @staticmethod
    def _align_valid_mask_to_reference(
        valid_mask: torch.Tensor,
        reference: torch.Tensor,
        *,
        mask_name: str,
    ) -> torch.Tensor:
        """Align a validity mask to the shape/channels of a reference tensor."""
        mask = valid_mask
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.ndim != 4:
            raise RuntimeError(f"{mask_name} must be shaped as (B,C,H,W) or (B,H,W).")
        if int(mask.size(0)) != int(reference.size(0)):
            raise RuntimeError(
                f"{mask_name} batch size does not match reference batch size."
            )
        if int(mask.size(-2)) != int(reference.size(-2)) or int(mask.size(-1)) != int(
            reference.size(-1)
        ):
            raise RuntimeError(
                f"{mask_name} spatial shape does not match reference tensor."
            )
        if int(mask.size(1)) == int(reference.size(1)):
            return mask
        if int(mask.size(1)) == 1 and int(reference.size(1)) > 1:
            return mask.expand(-1, int(reference.size(1)), -1, -1)
        if int(reference.size(1)) == 1 and int(mask.size(1)) > 1:
            return mask.amax(dim=1, keepdim=True)
        raise RuntimeError(
            f"{mask_name} channels ({int(mask.size(1))}) do not match reference "
            f"channels ({int(reference.size(1))}) and cannot be broadcast."
        )

    def _require_batch_tensor(self, batch: dict[str, Any], key: str) -> torch.Tensor:
        """Return a required tensor from a batch or fail with a clear error."""
        if key not in batch or batch[key] is None:
            raise RuntimeError(
                f"model.output_fields={list(self.output_fields)} requires batch[{key}]."
            )
        value = batch[key]
        if not torch.is_tensor(value):
            raise RuntimeError(f"batch[{key}] must be a torch.Tensor.")
        return value

    @staticmethod
    def _validate_stack_shape(
        reference: torch.Tensor,
        tensor: torch.Tensor,
        *,
        reference_key: str,
        key: str,
    ) -> None:
        """Validate that two model-field tensors can be concatenated by channel."""
        if int(tensor.ndim) != int(reference.ndim):
            raise RuntimeError(
                f"batch[{key}] ndim ({int(tensor.ndim)}) does not match "
                f"batch[{reference_key}] ndim ({int(reference.ndim)})."
            )
        if int(tensor.ndim) < 2:
            raise RuntimeError(
                f"batch[{key}] must include batch and channel dimensions."
            )
        if int(tensor.size(0)) != int(reference.size(0)):
            raise RuntimeError(
                f"batch[{key}] batch size does not match batch[{reference_key}]."
            )
        if tuple(tensor.shape[2:]) != tuple(reference.shape[2:]):
            raise RuntimeError(
                f"batch[{key}] spatial shape does not match batch[{reference_key}]."
            )

    def _field_batch_key(self, field: str, *, role: str) -> str:
        """Return the dataset batch key for a configured output field."""
        if field == "temperature":
            return role
        if field == "salinity":
            return f"{role}_salinity"
        raise RuntimeError(f"Unsupported output field: {field}.")

    def _stack_output_tensor(
        self,
        batch: dict[str, Any],
        *,
        temperature_key: str,
        salinity_key: str,
    ) -> torch.Tensor:
        """Stack configured output fields along the channel dimension."""
        key_by_field = {"temperature": temperature_key, "salinity": salinity_key}
        tensors: list[torch.Tensor] = []
        reference: torch.Tensor | None = None
        reference_key: str | None = None
        for field in self.output_fields:
            key = key_by_field[field]
            tensor = self._require_batch_tensor(batch, key)
            if reference is None:
                reference = tensor
                reference_key = key
            else:
                # Temperature and salinity stay separate in the dataset and are joined
                # only for the channel-agnostic diffusion model.
                self._validate_stack_shape(
                    reference,
                    tensor,
                    reference_key=str(reference_key),
                    key=key,
                )
            tensors.append(tensor)
        if len(tensors) == 1:
            return tensors[0]
        return torch.cat(tensors, dim=1)

    def _prepare_model_batch_tensors(
        self, batch: dict[str, Any], *, include_y: bool
    ) -> dict[str, torch.Tensor]:
        """Build model-facing tensors from explicit dataset batch fields."""
        model_batch = {
            "x": self._stack_output_tensor(
                batch, temperature_key="x", salinity_key="x_salinity"
            ),
            "x_valid_mask": self._stack_output_tensor(
                batch,
                temperature_key="x_valid_mask",
                salinity_key="x_salinity_valid_mask",
            ),
            "y_valid_mask": self._stack_output_tensor(
                batch,
                temperature_key="y_valid_mask",
                salinity_key="y_salinity_valid_mask",
            ),
        }
        if include_y:
            model_batch["y"] = self._stack_output_tensor(
                batch, temperature_key="y", salinity_key="y_salinity"
            )
        return model_batch

    def _prepare_dense_supervision_weight(
        self, batch: dict[str, Any]
    ) -> torch.Tensor | None:
        """Stack optional synthetic-prior confidence weights by output field."""
        if self.ambient_occlusion_enabled:
            return None
        keys = {
            "temperature": ("y", "y_supervision_weight"),
            "salinity": ("y_salinity", "y_salinity_supervision_weight"),
        }
        if not any(keys[field][1] in batch for field in self.output_fields):
            return None
        weights: list[torch.Tensor] = []
        for field in self.output_fields:
            target_key, weight_key = keys[field]
            target = self._require_batch_tensor(batch, target_key)
            weight = batch.get(weight_key)
            if weight is None:
                weight = torch.ones_like(target)
            elif not torch.is_tensor(weight):
                raise RuntimeError(f"batch['{weight_key}'] must be a tensor.")
            self._validate_stack_shape(
                target, weight, reference_key=target_key, key=weight_key
            )
            weights.append(weight)
        return weights[0] if len(weights) == 1 else torch.cat(weights, dim=1)

    def _prepare_depth_context(
        self, batch: dict[str, Any], reference: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Load physical domain and background without deriving either from observations."""
        wet_mask = None
        background = None
        if self.condition_use_wet_mask or self.mask_diffusion_with_wet_mask:
            wet_mask = self._stack_output_tensor(
                batch, temperature_key="wet_mask", salinity_key="wet_mask_salinity"
            )
            self._validate_stack_shape(
                reference, wet_mask, reference_key="x", key="wet_mask"
            )
            if wet_mask.shape != reference.shape or not torch.isfinite(wet_mask).all():
                raise ValueError(
                    "wet_mask must be finite with one channel per output depth."
                )
            wet_mask = wet_mask.to(device=reference.device) > 0.5
            # A mismatched bathymetry must fail, never silently discard supervised water.
            target_mask = self._stack_output_tensor(
                batch,
                temperature_key="y_valid_mask",
                salinity_key="y_salinity_valid_mask",
            )
            if bool(((target_mask > 0.5) & ~wet_mask).any()):
                raise ValueError(
                    "Target-valid water lies outside the configured static wet domain."
                )
        if self.climatology_residual:
            background = self._stack_output_tensor(
                batch,
                temperature_key="climatology",
                salinity_key="climatology_salinity",
            ).to(device=reference.device, dtype=reference.dtype)
            if (
                background.shape != reference.shape
                or not torch.isfinite(background).all()
            ):
                raise ValueError(
                    "climatology must be finite and match the output field shape."
                )
            if wet_mask is not None:
                background = torch.where(wet_mask, background, 0.0)
        return wet_mask, background

    def _restrict_condition_to_wet_domain(
        self,
        values: torch.Tensor,
        valid_mask: torch.Tensor | None,
        wet_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Remove dry cells from conditioning values and their observation mask.

        The dataset's observation-support mask describes EN4/Argo availability and
        can therefore contain a value over a cell excluded by the static GLORYS
        wet domain.  When the wet-domain feature is enabled, that cell must not
        become a known pixel or contribute a climatology residual.
        """
        if wet_mask is None:
            return values, valid_mask
        wet = (
            self._align_valid_mask_to_reference(
                wet_mask.to(device=values.device, dtype=values.dtype),
                values,
                mask_name="wet_mask",
            )
            > 0.5
        )
        restricted_values = torch.where(wet, values, torch.zeros_like(values))
        if valid_mask is None:
            return restricted_values, None
        aligned_valid_mask = self._align_valid_mask_to_reference(
            valid_mask.to(device=values.device, dtype=values.dtype),
            values,
            mask_name="x_valid_mask",
        )
        return restricted_values, aligned_valid_mask * wet.to(
            dtype=aligned_valid_mask.dtype
        )

    @staticmethod
    def _subtract_background(
        values: torch.Tensor,
        valid_mask: torch.Tensor,
        background: torch.Tensor | None,
    ) -> torch.Tensor:
        """Express valid values as anomalies while leaving missing-value fill at zero."""
        if background is None:
            return values
        return torch.where(valid_mask > 0.5, values - background, 0.0)

    def _split_output_tensor(
        self, tensor: torch.Tensor, batch: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        """Split a model output tensor back into configured output fields."""
        if int(tensor.ndim) < 2:
            raise RuntimeError("Output tensors must include channel dimension.")

        channels_by_field: dict[str, int] = {}
        expected_channels = 0
        for field in self.output_fields:
            key = self._field_batch_key(field, role="x")
            field_tensor = self._require_batch_tensor(batch, key)
            channels_by_field[field] = int(field_tensor.size(1))
            expected_channels += channels_by_field[field]

        if int(tensor.size(1)) != expected_channels:
            raise RuntimeError(
                "Output channel mismatch: "
                f"got {int(tensor.size(1))}, expected {expected_channels}."
            )

        split: dict[str, torch.Tensor] = {}
        start = 0
        for field in self.output_fields:
            end = start + channels_by_field[field]
            split[field] = tensor[:, start:end]
            start = end
        return split

    def _postprocess_prediction_field(
        self,
        normalized: torch.Tensor,
        valid_mask: torch.Tensor | None,
        land_mask: torch.Tensor | None,
        output_land_mask: torch.Tensor | None,
        *,
        normalize_fn: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Denormalize and apply standard prediction post-processing."""
        denorm = normalize_fn(mode="denorm", tensor=normalized)
        denorm = self._apply_postprocess_gaussian_blur(denorm)
        denorm_for_plot = self._apply_postprocess_invalid_to_nan(denorm, valid_mask)
        denorm = self._apply_postprocess_invalid_to_nan(denorm, valid_mask)
        denorm_for_plot = self._apply_postprocess_land_to_zero(
            denorm_for_plot, land_mask
        )
        denorm = self._apply_postprocess_land_to_zero(denorm, land_mask)
        denorm_for_plot = self._apply_postprocess_land_to_zero(
            denorm_for_plot, output_land_mask
        )
        denorm = self._apply_postprocess_land_to_zero(denorm, output_land_mask)
        return denorm, denorm_for_plot

    def _build_prediction_outputs(
        self,
        y_hat: torch.Tensor,
        batch: dict[str, Any],
        *,
        y_valid_mask: torch.Tensor | None,
        land_mask: torch.Tensor | None,
        output_land_mask: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Build predict_step output tensors in normalized and physical units."""
        normalize_by_field = {
            "temperature": temperature_normalize,
            "salinity": salinity_normalize,
        }
        if len(self.output_fields) == 1:
            field = self.output_fields[0]
            y_hat_denorm, y_hat_denorm_for_plot = self._postprocess_prediction_field(
                y_hat,
                y_valid_mask,
                land_mask,
                output_land_mask,
                normalize_fn=normalize_by_field[field],
            )
            return {
                "y_hat": y_hat,
                f"y_hat_{field}": y_hat,
                f"y_hat_{field}_denorm": y_hat_denorm,
                f"y_hat_{field}_denorm_for_plot": y_hat_denorm_for_plot,
                "y_hat_denorm": y_hat_denorm,
                "y_hat_denorm_for_plot": y_hat_denorm_for_plot,
            }

        y_hat_by_field = self._split_output_tensor(y_hat, batch)
        mask_by_field = (
            self._split_output_tensor(y_valid_mask, batch)
            if y_valid_mask is not None
            else {field: None for field in self.output_fields}
        )

        outputs: dict[str, torch.Tensor] = {"y_hat": y_hat}
        denorm_by_field: dict[str, torch.Tensor] = {}
        denorm_for_plot_by_field: dict[str, torch.Tensor] = {}
        for field in self.output_fields:
            field_denorm, field_denorm_for_plot = self._postprocess_prediction_field(
                y_hat_by_field[field],
                mask_by_field[field],
                land_mask,
                output_land_mask,
                normalize_fn=normalize_by_field[field],
            )
            outputs[f"y_hat_{field}"] = y_hat_by_field[field]
            outputs[f"y_hat_{field}_denorm"] = field_denorm
            outputs[f"y_hat_{field}_denorm_for_plot"] = field_denorm_for_plot
            denorm_by_field[field] = field_denorm
            denorm_for_plot_by_field[field] = field_denorm_for_plot

        # Historical aliases point to temperature in joint mode; single-field runs point
        # to their active physical variable.
        alias_field = (
            "temperature"
            if "temperature" in self.output_fields
            else self.output_fields[0]
        )
        outputs["y_hat_denorm"] = denorm_by_field[alias_field]
        outputs["y_hat_denorm_for_plot"] = denorm_for_plot_by_field[alias_field]
        return outputs

    def _normalize_uncertainty_raster(self, tensor: torch.Tensor) -> torch.Tensor:
        """Normalize uncertainty rasters to 0-1 while preserving invalid pixels."""
        normalized = torch.empty_like(tensor)
        for batch_idx in range(int(tensor.size(0))):
            for channel_idx in range(int(tensor.size(1))):
                raster = tensor[batch_idx, channel_idx]
                finite_mask = torch.isfinite(raster)
                normalized_raster = torch.full_like(raster, float("nan"))
                if finite_mask.any():
                    finite_values = raster[finite_mask]
                    raster_min = finite_values.min()
                    raster_max = finite_values.max()
                    value_range = raster_max - raster_min
                    if bool(value_range > 0):
                        normalized_raster[finite_mask] = (
                            finite_values - raster_min
                        ) / value_range
                    else:
                        # Flat rasters still carry useful "no contrast" information.
                        normalized_raster[finite_mask] = torch.zeros_like(finite_values)
                normalized[batch_idx, channel_idx] = normalized_raster
        return normalized

    def _collapse_uncertainty_channels(self, tensor: torch.Tensor) -> torch.Tensor:
        """Collapse per-depth/channel uncertainty into one spatial raster."""
        if int(tensor.ndim) != 4:
            raise RuntimeError(
                f"Uncertainty tensors must be shaped (B,C,H,W), got {tuple(tensor.shape)}."
            )
        return torch.nanmean(tensor, dim=1, keepdim=True)

    def _split_prediction_samples(
        self, samples: list[tuple[int, torch.Tensor]], batch: dict[str, Any]
    ) -> list[tuple[int, torch.Tensor]]:
        """Return the primary field samples for legacy validation diagnostics."""
        if len(self.output_fields) == 1:
            return samples
        primary_field = (
            "temperature"
            if "temperature" in self.output_fields
            else self.output_fields[0]
        )
        return [
            (step, self._split_output_tensor(sample, batch)[primary_field])
            for step, sample in samples
        ]

    def _cache_validation_batch(self, batch: dict[str, Any], *, n_cache: int) -> None:
        """Cache the raw validation batch fields needed by predict_step."""
        keys = [
            "x",
            "y",
            "y_glorys",
            "eo",
            "x_valid_mask",
            "y_valid_mask",
            "y_glorys_valid_mask",
            "land_mask",
            "coords",
            "date",
            "wet_mask",
            "climatology",
        ]
        if self.predicts_salinity:
            keys.extend(
                [
                    "x_salinity",
                    "y_salinity",
                    "y_salinity_glorys",
                    "x_salinity_valid_mask",
                    "y_salinity_valid_mask",
                    "y_salinity_glorys_valid_mask",
                    "wet_mask_salinity",
                    "climatology_salinity",
                ]
            )

        cached: dict[str, Any] = {}
        for key in keys:
            value = batch.get(key)
            if value is None:
                cached[key] = None
            elif torch.is_tensor(value):
                cached[key] = value[:n_cache].detach()
            else:
                cached[key] = value
        self._cached_val_example = cached

    def _build_ambient_further_valid_mask(
        self,
        valid_mask: torch.Tensor | None,
        *,
        reference: torch.Tensor,
    ) -> torch.Tensor | None:
        """Sample ~A from A by dropping additional observed pixels with probability delta."""
        if valid_mask is None:
            return None

        base_mask = (valid_mask > 0.5).to(
            dtype=reference.dtype, device=reference.device
        )
        base_mask = self._align_valid_mask_to_reference(
            base_mask, reference, mask_name="valid_mask"
        )
        if not self.ambient_occlusion_enabled:
            return base_mask
        if self.ambient_further_drop_prob <= 0.0:
            return base_mask

        keep_prob = 1.0 - self.ambient_further_drop_prob
        bsz, channels, height, width = base_mask.shape
        if self.ambient_shared_spatial_mask:
            keep_draw = (
                torch.rand((bsz, 1, height, width), device=base_mask.device) < keep_prob
            ).to(dtype=base_mask.dtype)
            if channels > 1:
                keep_draw = keep_draw.expand(-1, channels, -1, -1)
        else:
            keep_draw = (torch.rand_like(base_mask) < keep_prob).to(
                dtype=base_mask.dtype
            )

        # Further corruption only removes existing observations; it cannot add new ones.
        further_mask = base_mask * keep_draw
        if self.ambient_min_kept_observed_pixels <= 0:
            return further_mask

        flat_base = base_mask.reshape(bsz, -1)
        flat_further = further_mask.reshape(bsz, -1)
        for batch_idx in range(bsz):
            observed_idx = torch.nonzero(
                flat_base[batch_idx] > 0.5, as_tuple=False
            ).squeeze(1)
            if observed_idx.numel() == 0:
                continue
            min_keep = min(
                self.ambient_min_kept_observed_pixels, int(observed_idx.numel())
            )
            kept = int((flat_further[batch_idx] > 0.5).sum().item())
            if kept >= min_keep:
                continue
            # Keep random originally-observed positions so ambient supervision is never degenerate.
            needed = min_keep - kept
            choose = torch.randperm(
                int(observed_idx.numel()), device=observed_idx.device
            )[:needed]
            flat_further[batch_idx, observed_idx[choose]] = 1.0
        return flat_further.view_as(further_mask)

    def _build_ambient_loss_mask(
        self,
        *,
        reference: torch.Tensor,
        x_valid_mask: torch.Tensor | None,
        y_valid_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        gate_mask: torch.Tensor | None = None
        if y_valid_mask is not None:
            gate_mask = (y_valid_mask > 0.5).to(
                dtype=reference.dtype, device=reference.device
            )
            gate_mask = self._align_valid_mask_to_reference(
                gate_mask, reference, mask_name="y_valid_mask"
            )
        if x_valid_mask is not None:
            x_observed_mask = (x_valid_mask > 0.5).to(
                dtype=reference.dtype,
                device=reference.device,
            )
            x_observed_mask = self._align_valid_mask_to_reference(
                x_observed_mask, reference, mask_name="x_valid_mask"
            )
            gate_mask = (
                x_observed_mask if gate_mask is None else (gate_mask * x_observed_mask)
            )
        return gate_mask

    def _build_standard_loss_mask(
        self,
        *,
        reference: torch.Tensor,
        y_valid_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if y_valid_mask is None:
            return None
        loss_mask = (y_valid_mask > 0.5).to(
            dtype=reference.dtype, device=reference.device
        )
        return self._align_valid_mask_to_reference(
            loss_mask, reference, mask_name="y_valid_mask"
        )

    def _build_task_supervision_mask(
        self,
        *,
        reference: torch.Tensor,
        x_valid_mask: torch.Tensor | None,
        y_valid_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        # Standard mode supervises the full valid y field. Ambient mode supervises the
        # original x support, but only at depths where y/GLORYS is actually valid.
        if self.ambient_occlusion_enabled:
            return self._build_ambient_loss_mask(
                reference=reference,
                x_valid_mask=x_valid_mask,
                y_valid_mask=y_valid_mask,
            )
        return self._build_standard_loss_mask(
            reference=reference,
            y_valid_mask=y_valid_mask,
        )

    def _coastal_loss_kwargs(self) -> dict[str, Any]:
        """Return coastal loss options passed to the diffusion process."""
        return {
            "coastal_loss_enabled": self.coastal_loss_enabled,
            "coastal_loss_radius_px": self.coastal_loss_radius_px,
            "coastal_loss_weight": self.coastal_loss_weight,
            "coastal_loss_ramp": self.coastal_loss_ramp,
        }

    def _log_coastal_loss_stats(
        self,
        *,
        prefix: str,
        reference: torch.Tensor,
        loss_mask: torch.Tensor | None,
        land_mask: torch.Tensor | None,
        batch_size: int,
    ) -> None:
        """Log summary statistics for the active coastal loss weighting."""
        if not self.coastal_loss_enabled or loss_mask is None or land_mask is None:
            return
        supervised_mask = DenoisingDiffusionConditionalProcess._build_valid_mask(
            loss_mask, reference, mode="observed"
        )
        if supervised_mask is None:
            return
        ocean_mask = DenoisingDiffusionConditionalProcess._build_land_mask(
            land_mask, reference
        )
        if ocean_mask is not None:
            supervised_mask = supervised_mask * ocean_mask
        coastal_weights = (
            DenoisingDiffusionConditionalProcess._build_coastal_loss_weights(
                land_mask,
                reference,
                enabled=self.coastal_loss_enabled,
                radius_px=self.coastal_loss_radius_px,
                weight=self.coastal_loss_weight,
                ramp=self.coastal_loss_ramp,
            )
        )
        if coastal_weights is None:
            return
        denom = supervised_mask.sum()
        if denom.item() <= 0:
            return

        weighted_fraction = (
            (coastal_weights > 1.0).to(reference.dtype) * supervised_mask
        ).sum() / denom
        weight_mean = (coastal_weights * supervised_mask).sum() / denom
        on_step = prefix == "train"
        self.log(
            f"{prefix}/coastal_weight_mean",
            weight_mean,
            on_step=on_step,
            on_epoch=not on_step,
            logger=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        self.log(
            f"{prefix}/coastal_weighted_fraction",
            weighted_fraction,
            on_step=on_step,
            on_epoch=not on_step,
            logger=True,
            sync_dist=True,
            batch_size=batch_size,
        )

    def _combine_and_log_ocean_losses(
        self,
        *,
        prefix: str,
        loss_ambient: torch.Tensor,
        diffusion_context: dict[str, torch.Tensor] | None,
        target: torch.Tensor,
        model_batch: dict[str, torch.Tensor],
        land_mask: torch.Tensor | None,
        on_step: bool,
        on_epoch: bool,
    ) -> torch.Tensor:
        """Combine configured ocean losses and log each component."""
        x0_pred = target if diffusion_context is None else diffusion_context["x0_pred"]
        total_loss, components = self.ocean_loss(
            loss_ambient=loss_ambient,
            x0_pred=x0_pred,
            obs_grid=model_batch.get("x"),
            obs_mask_grid=model_batch.get("x_valid_mask"),
            valid_mask=model_batch.get("y_valid_mask"),
            land_mask=land_mask,
            target_grid=model_batch.get("y"),
            target_mask_grid=model_batch.get("y_valid_mask"),
            t=None if diffusion_context is None else diffusion_context.get("t"),
            alphas_cumprod=self.model.forward_process.alphas_cumprod,
        )
        batch_size = int(target.size(0))
        for name, value in components.items():
            self.log(
                f"{prefix}/{name}",
                value,
                on_step=on_step,
                on_epoch=on_epoch,
                prog_bar=False,
                logger=True,
                sync_dist=True,
                batch_size=batch_size,
            )
        return total_loss

    def _prepare_condition_for_model(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None,
        *,
        eo: torch.Tensor | None = None,
        land_mask: torch.Tensor | None = None,
        wet_mask: torch.Tensor | None = None,
        background: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Keep conditioning data in the same normalized range as diffusion targets.
        """Helper that computes prepare condition for model.

        Args:
            x (torch.Tensor): Tensor input for the computation.
            valid_mask (torch.Tensor | None): Mask tensor controlling valid or known pixels.
            eo (torch.Tensor | None): Tensor input for the computation.
            land_mask (torch.Tensor | None): GLORYS spatial-support mask.
            wet_mask (torch.Tensor | None): Physical ocean support at each depth.
            background (torch.Tensor | None): Absolute normalized climatology channels.

        Returns:
            torch.Tensor: Tensor output produced by this call.
        """
        condition_parts: list[torch.Tensor] = []
        if self.condition_include_eo:
            if eo is None:
                raise RuntimeError("condition_include_eo=true requires batch['eo'].")
            if eo.ndim != 4 or int(eo.size(1)) != self.condition_eo_channels:
                raise RuntimeError(
                    "batch['eo'] channel mismatch: "
                    f"got shape {tuple(eo.shape)}, expected "
                    f"(B,{self.condition_eo_channels},H,W)."
                )
            condition_parts.append(self.input_T(eo))

        data_t = self.input_T(x)
        if wet_mask is not None:
            data_t = torch.where(wet_mask > 0.5, data_t, 0.0)
        condition_parts.append(data_t)

        mask_t = self._prepare_condition_mask(
            valid_mask,
            batch_size=int(data_t.size(0)),
            height=int(data_t.size(-2)),
            width=int(data_t.size(-1)),
        )
        if mask_t is not None:
            # Keep mask numeric and device-aligned for concatenation with data channels.
            mask_t = mask_t.to(device=data_t.device, dtype=data_t.dtype)
            # Mask channel remains as-is; it is a semantic conditioning signal.
            condition_parts.append(mask_t)

        land_t = self._prepare_land_condition_mask(
            land_mask,
            batch_size=int(data_t.size(0)),
            height=int(data_t.size(-2)),
            width=int(data_t.size(-1)),
        )
        if land_t is not None:
            # This channel marks the GLORYS model domain, not ARGO observation support.
            land_t = land_t.to(device=data_t.device, dtype=data_t.dtype)
            condition_parts.append(land_t)

        if self.condition_use_wet_mask:
            if wet_mask is None:
                raise ValueError(
                    "condition_use_wet_mask requires a static per-depth wet_mask."
                )
            condition_parts.append(
                wet_mask.to(dtype=data_t.dtype, device=data_t.device)
            )
        if self.climatology_residual:
            if background is None:
                raise ValueError(
                    "climatology_residual requires a fitted climatology background."
                )
            condition_parts.append(background)

        condition = torch.cat(condition_parts, dim=1)
        expected_channels = int(getattr(self.model, "condition_channels", 0))
        if expected_channels > 0 and int(condition.size(1)) != expected_channels:
            raise RuntimeError(
                "Conditioning channel mismatch: "
                f"built={int(condition.size(1))}, expected={expected_channels}. "
                "Check condition_channels / condition_mask_channels / "
                "condition_include_eo / condition_use_valid_mask / "
                "condition_use_land_mask."
            )
        return condition

    def _extract_known_values_and_mask(
        self, data: torch.Tensor, valid_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Helper that computes extract known values and mask.

        Args:
            data (torch.Tensor): Tensor input for the computation.
            valid_mask (torch.Tensor | None): Mask tensor controlling valid or known pixels.

        Returns:
            tuple[torch.Tensor | None, torch.Tensor | None]: Tuple containing computed outputs.
        """
        if valid_mask is None:
            return None, None

        known_mask = (valid_mask > 0.5).float()
        if known_mask.ndim == 3:
            known_mask = known_mask.unsqueeze(1)

        data_t = self.input_T(data)
        data_channels = int(data_t.size(1))
        generated_channels = int(self.model.generated_channels)
        if known_mask.ndim == 4:
            # Preserve per-channel known masks when they already match generated channels.
            if int(known_mask.size(1)) == generated_channels:
                pass
            elif int(known_mask.size(1)) == 1 and generated_channels > 1:
                known_mask = known_mask.expand(-1, generated_channels, -1, -1)
            elif generated_channels == 1 and int(known_mask.size(1)) > 1:
                known_mask = known_mask.amax(dim=1, keepdim=True)
            else:
                known_mask = known_mask.amax(dim=1, keepdim=True)
                if generated_channels > 1:
                    known_mask = known_mask.expand(-1, generated_channels, -1, -1)

        if data_channels == generated_channels:
            known_values = data_t
        elif data_channels == 1 and generated_channels > 1:
            known_values = data_t.repeat(1, generated_channels, 1, 1)
        else:
            if not self._warned_known_pixel_mismatch:
                warnings.warn(
                    "Known-pixel clamping skipped: condition data channels "
                    f"({data_channels}) do not match generated channels "
                    f"({generated_channels}).",
                    stacklevel=2,
                )
                self._warned_known_pixel_mismatch = True
            return None, None

        return known_values, known_mask

    @torch.no_grad()
    def forward(
        self,
        condition: torch.Tensor,
        sampler: torch.nn.Module | None = None,
        verbose: bool = False,
        clamp_known_pixels: bool | None = None,
        *,
        known_mask: torch.Tensor | None = None,
        known_values: torch.Tensor | None = None,
        wet_mask: torch.Tensor | None = None,
        coords: torch.Tensor | None = None,
        date: torch.Tensor | None = None,
        return_intermediates: bool = False,
        intermediate_step_indices: list[int] | None = None,
        return_x0_intermediates: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, list[tuple[int, torch.Tensor]]]
        | tuple[
            torch.Tensor,
            list[tuple[int, torch.Tensor]],
            list[tuple[int, torch.Tensor]],
        ]
    ):
        """Run the module forward computation.

        Args:
            condition (torch.Tensor): Tensor input for the computation.
            sampler (torch.nn.Module | None): Sampler instance used for reverse diffusion.
            verbose (bool): Boolean flag controlling behavior.
            clamp_known_pixels (bool | None): Boolean flag controlling behavior.
            known_mask (torch.Tensor | None): Mask tensor controlling valid or known pixels.
            known_values (torch.Tensor | None): Tensor input for the computation.
            wet_mask (torch.Tensor | None): Physical ocean support for the reverse chain.
            coords (torch.Tensor | None): Coordinate conditioning values.
            date (torch.Tensor | None): Date conditioning values.
            return_intermediates (bool): Boolean flag controlling behavior.
            intermediate_step_indices (list[int] | None): Input value.
            return_x0_intermediates (bool): Boolean flag controlling behavior.

        Returns:
            torch.Tensor | tuple[torch.Tensor, list[tuple[int, torch.Tensor]]] | tuple[torch.Tensor, list[tuple[int, torch.Tensor]], list[tuple[int, torch.Tensor]]]: Tensor output produced by this call.
        """
        if not self.log_intermediates:
            return_intermediates = False
            intermediate_step_indices = None
        if not return_intermediates:
            return_x0_intermediates = False
        if self.mask_diffusion_with_wet_mask and wet_mask is None:
            raise ValueError(
                "Wet-domain sampling requires a static per-depth wet_mask."
            )
        if clamp_known_pixels is None:
            clamp_known_pixels = self.clamp_known_pixels
        if not clamp_known_pixels:
            known_values = None
            known_mask = None
        elif known_values is None or known_mask is None:
            # Caller did not provide known pixels; skip clamping.
            known_values = None
            known_mask = None
        model_output = self.model(
            condition,
            sampler=sampler,
            verbose=verbose,
            known_mask=known_mask,
            known_values=known_values,
            wet_mask=wet_mask if self.mask_diffusion_with_wet_mask else None,
            coord=coords,
            date=date,
            return_intermediates=return_intermediates,
            intermediate_step_indices=intermediate_step_indices,
            return_x0_intermediates=return_x0_intermediates,
        )
        if not return_intermediates:
            return self.output_T(model_output)

        if return_x0_intermediates:
            final_sample, intermediates, x0_intermediates = model_output
            out_intermediates = [
                (step_idx, self.output_T(sample_t))
                for step_idx, sample_t in intermediates
            ]
            out_x0_intermediates = [
                (step_idx, self.output_T(sample_t))
                for step_idx, sample_t in x0_intermediates
            ]
            return self.output_T(final_sample), out_intermediates, out_x0_intermediates

        final_sample, intermediates = model_output
        out_intermediates = [
            (step_idx, self.output_T(sample_t)) for step_idx, sample_t in intermediates
        ]
        return self.output_T(final_sample), out_intermediates

    def _masked_fraction(self, valid_mask: torch.Tensor | None) -> torch.Tensor:
        """Helper that computes masked fraction.

        Args:
            valid_mask (torch.Tensor | None): Mask tensor controlling valid or known pixels.

        Returns:
            torch.Tensor: Tensor output produced by this call.
        """
        if valid_mask is None:
            return torch.as_tensor(0.0, device=self.device)
        return (valid_mask < 0.5).float().mean()

    def _observed_fraction(self, valid_mask: torch.Tensor | None) -> torch.Tensor:
        """Helper that computes observed fraction."""
        if valid_mask is None:
            return torch.as_tensor(0.0, device=self.device)
        return (valid_mask > 0.5).float().mean()

    def _apply_postprocess_gaussian_blur(self, tensor: torch.Tensor) -> torch.Tensor:
        """Helper that computes apply postprocess gaussian blur.

        Args:
            tensor (torch.Tensor): Tensor input for the computation.

        Returns:
            torch.Tensor: Tensor output produced by this call.
        """
        if not self.postprocess_gaussian_blur_enabled:
            return tensor
        if self.postprocess_gaussian_blur_sigma <= 0.0:
            return tensor
        if tensor.ndim not in (3, 4):
            return tensor

        kernel_size = int(self.postprocess_gaussian_blur_kernel_size)
        if kernel_size <= 1:
            return tensor

        sigma = float(self.postprocess_gaussian_blur_sigma)
        # torchvision applies the same spatial kernel per channel/band (depthwise),
        # so all bands are blurred equally with no channel mixing.
        return tvf.gaussian_blur(
            tensor,
            kernel_size=[kernel_size, kernel_size],
            sigma=[sigma, sigma],
        )

    def _apply_postprocess_invalid_to_nan(
        self, tensor: torch.Tensor, valid_mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Mask invalid denormalized output pixels to NaN using the task-valid mask.

        Args:
            tensor (torch.Tensor): Tensor input for the computation.
            valid_mask (torch.Tensor | None): Mask tensor selecting valid output support.

        Returns:
            torch.Tensor: Tensor output produced by this call.
        """
        if valid_mask is None:
            return tensor
        if tensor.ndim not in (3, 4):
            return tensor
        keep_mask = (valid_mask > 0.5).to(dtype=tensor.dtype, device=tensor.device)
        keep_mask = self._align_valid_mask_to_reference(
            keep_mask, tensor, mask_name="y_valid_mask"
        )
        return torch.where(
            keep_mask > 0.5, tensor, torch.full_like(tensor, float("nan"))
        )

    def _apply_postprocess_land_to_zero(
        self, tensor: torch.Tensor, land_mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Zero non-ocean prediction pixels when a land mask is available."""
        if land_mask is None:
            return tensor
        if tensor.ndim not in (3, 4):
            return tensor
        ocean_mask = (land_mask > 0.5).to(dtype=tensor.dtype, device=tensor.device)
        ocean_mask = self._align_valid_mask_to_reference(
            ocean_mask, tensor, mask_name="land_mask"
        )
        # Dataset samples keep ocean pixels as 1 and land pixels as 0.
        return torch.where(ocean_mask > 0.5, tensor, torch.zeros_like(tensor))

    def _mask_eval_support_with_land(
        self,
        eval_mask: torch.Tensor | None,
        land_mask: torch.Tensor | None,
        *,
        reference: torch.Tensor,
        mask_name: str = "land_mask",
    ) -> torch.Tensor | None:
        """Intersect an evaluation mask with a spatial ocean mask."""
        if land_mask is None:
            return eval_mask
        ocean_mask = (land_mask > 0.5).to(
            dtype=reference.dtype, device=reference.device
        )
        ocean_mask = self._align_valid_mask_to_reference(
            ocean_mask, reference, mask_name=mask_name
        )
        if eval_mask is None:
            return ocean_mask
        eval_mask_t = eval_mask.to(dtype=reference.dtype, device=reference.device)
        eval_mask_t = self._align_valid_mask_to_reference(
            eval_mask_t, reference, mask_name="eval_mask"
        )
        return eval_mask_t * ocean_mask

    def _apply_postprocess_merge_observed_pixels(
        self,
        generated: torch.Tensor,
        observed: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Helper that computes apply postprocess merge observed pixels.

        Args:
            generated (torch.Tensor): Tensor input for the computation.
            observed (torch.Tensor): Tensor input for the computation.
            valid_mask (torch.Tensor | None): Mask tensor controlling valid or known pixels.

        Returns:
            torch.Tensor: Tensor output produced by this call.
        """
        if valid_mask is None:
            return generated
        if generated.ndim != 4 or observed.ndim != 4:
            return generated
        keep_mask = (valid_mask > 0.5).to(
            dtype=generated.dtype, device=generated.device
        )
        if keep_mask.ndim == 3:
            keep_mask = keep_mask.unsqueeze(1)
        if keep_mask.ndim != 4:
            raise RuntimeError(
                "valid_mask must be shaped as (B,C,H,W) or (B,H,W) in predict_step."
            )
        if (
            keep_mask.shape[0] != generated.shape[0]
            or keep_mask.shape[2:] != generated.shape[2:]
        ):
            raise RuntimeError(
                f"valid_mask shape {tuple(keep_mask.shape)} does not match generated "
                f"shape {tuple(generated.shape)}."
            )
        if keep_mask.size(1) == 1 and generated.size(1) > 1:
            keep_mask = keep_mask.expand(-1, generated.size(1), -1, -1)
        elif keep_mask.size(1) != generated.size(1):
            raise RuntimeError(
                "valid_mask channels must match generated channels or be 1 "
                f"(got mask={int(keep_mask.size(1))}, generated={int(generated.size(1))})."
            )
        if observed.shape != generated.shape:
            if (
                observed.shape[0] == generated.shape[0]
                and observed.shape[2:] == generated.shape[2:]
                and observed.size(1) == 1
                and generated.size(1) > 1
            ):
                observed = observed.expand(-1, generated.size(1), -1, -1)
            else:
                raise RuntimeError(
                    f"Observed tensor shape {tuple(observed.shape)} does not match "
                    f"generated shape {tuple(generated.shape)}."
                )
        # Ambient inference can preserve the originally observed x values while letting the
        # model fill the rest of the x support.
        return (generated * (1.0 - keep_mask)) + (observed * keep_mask)

    def test_step(
        self, batch: dict[str, Any], batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        """Provide a lightweight driver batch for callback-owned profile tests."""
        return None

    @torch.no_grad()
    def predict_step(
        self, batch: dict[str, Any], batch_idx: int, dataloader_idx: int = 0
    ) -> dict[str, Any]:
        """Compute predict step and return the result.

        Args:
            batch (dict[str, Any]): Input value.
            batch_idx (int): Zero-based index for selecting a sample or batch.
            dataloader_idx (int): Input value.

        Returns:
            dict[str, Any]: Dictionary containing computed outputs.
        """
        model_batch = self._prepare_model_batch_tensors(batch, include_y=False)
        x = model_batch["x"]
        eo = batch.get("eo")
        valid_mask = model_batch["x_valid_mask"]
        y_valid_mask = model_batch["y_valid_mask"]
        land_mask = batch.get("land_mask")
        output_land_mask = batch.get("output_land_mask")
        coords = batch.get("coords")
        date = batch.get("date")
        sampler = batch.get("sampler", self.val_sampler)
        clamp_known_pixels = batch.get("clamp_known_pixels", None)
        return_intermediates = bool(batch.get("return_intermediates", False))
        intermediate_step_indices = batch.get("intermediate_step_indices")
        verbose = bool(batch.get("verbose", False))

        condition_x = x
        condition_valid_mask = valid_mask
        further_valid_mask: torch.Tensor | None = None
        if self.ambient_occlusion_enabled:
            further_valid_mask = self._build_ambient_further_valid_mask(
                valid_mask, reference=x
            )
            if further_valid_mask is None:
                raise RuntimeError(
                    "ambient_occlusion.enabled=true requires batch['x_valid_mask']."
                )
            condition_x = x * further_valid_mask
            condition_valid_mask = further_valid_mask

        wet_mask, background = self._prepare_depth_context(batch, x)
        condition_x, condition_valid_mask = self._restrict_condition_to_wet_domain(
            condition_x, condition_valid_mask, wet_mask
        )
        condition_x = self._subtract_background(
            condition_x, condition_valid_mask, background
        )
        model_condition = self._prepare_condition_for_model(
            condition_x,
            condition_valid_mask,
            eo=eo,
            land_mask=land_mask,
            **(
                {"wet_mask": wet_mask, "background": background}
                if wet_mask is not None or background is not None
                else {}
            ),
        )
        known_values, known_mask = self._extract_known_values_and_mask(
            condition_x, condition_valid_mask
        )

        denoise_samples: list[tuple[int, torch.Tensor]] = []
        x0_denoise_samples: list[tuple[int, torch.Tensor]] = []
        if return_intermediates:
            y_hat, denoise_samples, x0_denoise_samples = self(
                model_condition,
                sampler=sampler,
                verbose=verbose,
                clamp_known_pixels=clamp_known_pixels,
                known_mask=known_mask,
                known_values=known_values,
                wet_mask=wet_mask,
                coords=coords,
                date=date,
                return_intermediates=True,
                intermediate_step_indices=intermediate_step_indices,
                return_x0_intermediates=True,
            )
        else:
            y_hat = self(
                model_condition,
                sampler=sampler,
                verbose=verbose,
                clamp_known_pixels=clamp_known_pixels,
                known_mask=known_mask,
                known_values=known_values,
                wet_mask=wet_mask,
                coords=coords,
                date=date,
            )

        if background is not None:
            # Restore the physical background exactly once, in the existing normalized units.
            y_hat = y_hat + background
            x0_denoise_samples = [
                (step, sample + background) for step, sample in x0_denoise_samples
            ]
            active_sampler = sampler if sampler is not None else self.model.sampler
            total_steps = int(active_sampler.num_timesteps)
            restored_samples = []
            for step, sample in denoise_samples:
                if step >= total_steps:
                    scale = background.new_tensor(1.0)
                else:
                    local_t = torch.tensor(
                        [total_steps - step - 1], device=background.device
                    )
                    train_t = self.model._sampler_train_timestep(
                        active_sampler, local_t
                    )
                    scale = (
                        self.model.forward_process.alphas_cumprod[train_t]
                        .sqrt()
                        .view(1, 1, 1, 1)
                    )
                # Noisy intermediates carry the forward-noised background, not clean x0.
                restored_samples.append((step, sample + scale * background))
            denoise_samples = restored_samples

        # Keep all post-processing centralized in Lightning inference. The final returned
        # fields are split back into their physical units when joint mode is enabled.
        prediction_outputs = self._build_prediction_outputs(
            y_hat,
            batch,
            y_valid_mask=y_valid_mask,
            land_mask=land_mask,
            output_land_mask=output_land_mask,
        )
        prediction_outputs.update(
            {
                "denoise_samples": denoise_samples,
                "x0_denoise_samples": x0_denoise_samples,
                "sampler": sampler,
                # Keep the ambient keep-mask available for downstream visualization.
                "further_valid_mask": further_valid_mask,
            }
        )
        return prediction_outputs

    @torch.no_grad()
    def uncertainty_step(
        self,
        batch: dict[str, Any],
        batch_idx: int,
        dataloader_idx: int = 0,
        num_samples: int = 20,
        sampler: torch.nn.Module | None = None,
        collapse_channels: bool = True,
    ) -> dict[str, Any]:
        """Estimate pixel-wise generation uncertainty from repeated predictions.

        Args:
            batch (dict[str, Any]): Input batch passed to prediction.
            batch_idx (int): Zero-based index for selecting a sample or batch.
            dataloader_idx (int): Dataloader index passed through to prediction.
            num_samples (int): Number of repeated generations used for uncertainty.
            sampler (torch.nn.Module | None): Optional sampler used only for this uncertainty pass.
            collapse_channels (bool): Collapse depth/channel uncertainty to one raster.

        Returns:
            dict[str, Any]: Dictionary containing uncertainty maps and metadata.
        """
        if int(num_samples) < 2:
            raise ValueError("num_samples must be at least 2 for uncertainty_step.")

        prediction_batch = dict(batch)
        prediction_batch["return_intermediates"] = False
        if sampler is not None:
            prediction_batch["sampler"] = sampler

        samples_by_field: dict[str, list[torch.Tensor]] = {
            field: [] for field in self.output_fields
        }
        sampler: torch.nn.Module | None = None
        further_valid_mask: torch.Tensor | None = None
        for _ in range(int(num_samples)):
            pred = self.predict_step(
                prediction_batch,
                batch_idx=batch_idx,
                dataloader_idx=dataloader_idx,
            )
            sampler = pred["sampler"]
            further_valid_mask = pred["further_valid_mask"]
            for field in self.output_fields:
                samples_by_field[field].append(pred[f"y_hat_{field}_denorm"])

        outputs: dict[str, Any] = {
            "uncertainty_num_samples": int(num_samples),
            "uncertainty_stat": "std",
            "sampler": sampler,
            "further_valid_mask": further_valid_mask,
        }
        uncertainty_by_field: dict[str, torch.Tensor] = {}
        for field in self.output_fields:
            stacked = torch.stack(samples_by_field[field], dim=0)
            # The repeated generations are the ensemble, so use population std.
            field_uncertainty = stacked.std(dim=0, unbiased=False)
            if collapse_channels:
                field_uncertainty = self._collapse_uncertainty_channels(
                    field_uncertainty
                )
            uncertainty_by_field[field] = field_uncertainty
            outputs[f"uncertainty_{field}"] = field_uncertainty
            outputs[f"uncertainty_{field}_normalized"] = (
                self._normalize_uncertainty_raster(field_uncertainty)
            )

        alias_field = (
            "temperature"
            if "temperature" in self.output_fields
            else self.output_fields[0]
        )
        outputs["uncertainty"] = uncertainty_by_field[alias_field]
        outputs["uncertainty_normalized"] = outputs[
            f"uncertainty_{alias_field}_normalized"
        ]
        return outputs

    def _log_validation_triplet_stats(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        *,
        prefix: str = "val_triplet",
    ) -> None:
        """Helper that computes log validation triplet stats.

        Args:
            x (torch.Tensor): Tensor input for the computation.
            y (torch.Tensor): Tensor input for the computation.
            y_hat (torch.Tensor): Tensor input for the computation.

        Returns:
            None: No value is returned.
        """
        x_min, x_mean, x_std = self._tensor_stats(x)
        y_min, y_mean, y_std = self._tensor_stats(y)
        y_hat_min, y_hat_mean, y_hat_std = self._tensor_stats(y_hat)
        sync_dist = self._should_sync_dist()

        self.log(
            f"{prefix}/min_x",
            x_min,
            on_step=False,
            on_epoch=True,
            logger=True,
            sync_dist=sync_dist,
            batch_size=y.size(0),
        )
        self.log(
            f"{prefix}/min_y",
            y_min,
            on_step=False,
            on_epoch=True,
            logger=True,
            sync_dist=sync_dist,
            batch_size=y.size(0),
        )
        self.log(
            f"{prefix}/min_y_hat",
            y_hat_min,
            on_step=False,
            on_epoch=True,
            logger=True,
            sync_dist=sync_dist,
            batch_size=y.size(0),
        )
        self.log(
            f"{prefix}/mean_x",
            x_mean,
            on_step=False,
            on_epoch=True,
            logger=True,
            sync_dist=sync_dist,
            batch_size=y.size(0),
        )
        self.log(
            f"{prefix}/mean_y",
            y_mean,
            on_step=False,
            on_epoch=True,
            logger=True,
            sync_dist=sync_dist,
            batch_size=y.size(0),
        )
        self.log(
            f"{prefix}/mean_y_hat",
            y_hat_mean,
            on_step=False,
            on_epoch=True,
            logger=True,
            sync_dist=sync_dist,
            batch_size=y.size(0),
        )
        self.log(
            f"{prefix}/std_x",
            x_std,
            on_step=False,
            on_epoch=True,
            logger=True,
            sync_dist=sync_dist,
            batch_size=y.size(0),
        )
        self.log(
            f"{prefix}/std_y",
            y_std,
            on_step=False,
            on_epoch=True,
            logger=True,
            sync_dist=sync_dist,
            batch_size=y.size(0),
        )
        self.log(
            f"{prefix}/std_y_hat",
            y_hat_std,
            on_step=False,
            on_epoch=True,
            logger=True,
            sync_dist=sync_dist,
            batch_size=y.size(0),
        )

    def _log_full_reconstruction_placeholders(self) -> None:
        """Emit placeholder metrics so every rank logs the same validation keys."""
        placeholder = torch.zeros((1, 1, 1, 1), device=self.device, dtype=torch.float32)
        placeholder_scalar = torch.zeros((), device=self.device, dtype=torch.float32)
        # Validation epoch-end diagnostics are optional, but the metric keys must stay
        # aligned across ranks so Lightning does not see different logging paths.
        self.log(
            "val/recon_mse_full_recon",
            placeholder_scalar,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
            batch_size=1,
        )
        self.log(
            "val/recon_l1_full_recon",
            placeholder_scalar,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
            batch_size=1,
        )
        self.log(
            "val/recon_psnr_full_recon",
            placeholder_scalar,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
            batch_size=1,
        )
        self.log(
            "val/recon_ssim_full_recon",
            placeholder_scalar,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=True,
            batch_size=1,
        )
        self._log_validation_triplet_stats(
            x=placeholder, y=placeholder, y_hat=placeholder
        )
        self._log_common_batch_stats(
            placeholder,
            prefix="val_pred",
            batch_size=1,
            on_step=False,
            on_epoch=True,
        )
        self._log_common_batch_stats(
            placeholder,
            prefix="val_target",
            batch_size=1,
            on_step=False,
            on_epoch=True,
        )

    def on_validation_epoch_start(self) -> None:
        # Reset cache every validation run to avoid carrying stale tensors forward.
        """Reset full-reconstruction state for the new validation epoch."""
        self._cached_val_example = None
        self._validation_en4_error_sums = None
        self._validation_en4_error_counts = None
        if not self.full_reconstruction_logging_enabled:
            self._cached_val_example = None
            return
        if (
            self.trainer is not None
            and self.trainer.sanity_checking
            and not self._logged_schedule_profile_in_sanity
        ):
            sampler_for_profile = (
                self.val_sampler if self.val_sampler is not None else self.model.sampler
            )
            if (
                sampler_for_profile is not None
                and int(sampler_for_profile.num_timesteps) > 0
            ):
                log_wandb_diffusion_schedule_profile(
                    logger=self.logger,
                    sampler=sampler_for_profile,
                    total_steps=int(sampler_for_profile.num_timesteps),
                    prefix="val_imgs",
                )
                self._logged_schedule_profile_in_sanity = True

    @torch.no_grad()
    def _accumulate_validation_en4_errors(
        self, batch: dict[str, Any], prediction: dict[str, Any]
    ) -> None:
        """Accumulate sparse EN4 errors for one complete validation batch."""
        if "temperature" not in self.output_fields:
            return
        x = batch.get("x")
        x_valid_mask = batch.get("x_valid_mask")
        if not torch.is_tensor(x) or not torch.is_tensor(x_valid_mask):
            return
        predicted = prediction.get("y_hat_temperature_denorm")
        if predicted is None and len(self.output_fields) == 1:
            predicted = prediction.get("y_hat_denorm")
        if not torch.is_tensor(predicted):
            return
        reference = temperature_normalize(mode="denorm", tensor=x)
        if predicted.shape != reference.shape:
            return
        reference_mask = self._align_valid_mask_to_reference(
            x_valid_mask.to(dtype=reference.dtype, device=reference.device),
            reference,
            mask_name="x_valid_mask",
        )
        glorys_source = batch.get("y_glorys")
        glorys_valid_mask = batch.get("y_glorys_valid_mask")
        if glorys_source is None:
            glorys_source = batch.get("y")
            glorys_valid_mask = batch.get("y_valid_mask")
        if not torch.is_tensor(glorys_source):
            return
        glorys = temperature_normalize(mode="denorm", tensor=glorys_source)
        if glorys.shape != reference.shape:
            return
        if torch.is_tensor(glorys_valid_mask):
            glorys_mask = self._align_valid_mask_to_reference(
                glorys_valid_mask.to(dtype=glorys.dtype, device=glorys.device),
                glorys,
                mask_name="y_glorys_valid_mask",
            )
        else:
            glorys_mask = torch.ones_like(glorys)
        valid = (
            (reference_mask > 0.5)
            & (glorys_mask > 0.5)
            & torch.isfinite(reference)
            & torch.isfinite(predicted)
            & torch.isfinite(glorys)
        )
        prediction_error = torch.where(
            valid, torch.abs(predicted - reference), torch.zeros_like(reference)
        )
        glorys_error = torch.where(
            valid, torch.abs(glorys - reference), torch.zeros_like(reference)
        )
        batch_sums = {
            "Prediction": prediction_error.sum(dim=(0, 2, 3)).detach().cpu().numpy(),
            "GLORYS": glorys_error.sum(dim=(0, 2, 3)).detach().cpu().numpy(),
        }
        batch_counts = valid.sum(dim=(0, 2, 3)).detach().cpu().numpy()
        if self._validation_en4_error_sums is None:
            self._validation_en4_error_sums = {
                label: np.zeros_like(values, dtype=np.float64)
                for label, values in batch_sums.items()
            }
            self._validation_en4_error_counts = np.zeros_like(
                batch_counts, dtype=np.float64
            )
        for label, values in batch_sums.items():
            self._validation_en4_error_sums[label] += values
        self._validation_en4_error_counts += batch_counts

    def _log_all_validation_en4_errors(self) -> None:
        """Log the main EN4 error plot aggregated over all validation batches."""
        if (
            self._validation_en4_error_sums is None
            or self._validation_en4_error_counts is None
        ):
            return
        sum_tensors = {
            label: torch.as_tensor(values, device=self.device, dtype=torch.float64)
            for label, values in self._validation_en4_error_sums.items()
        }
        counts = torch.as_tensor(
            self._validation_en4_error_counts, device=self.device, dtype=torch.float64
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            for values in sum_tensors.values():
                torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
        mean_errors = {
            label: torch.where(
                counts > 0.0,
                values / counts.clamp_min(1.0),
                torch.full_like(values, float("nan")),
            )
            for label, values in sum_tensors.items()
        }
        log_wandb_average_depth_errors(
            logger=self.logger,
            predictions=mean_errors,
            reference=torch.zeros_like(next(iter(mean_errors.values()))),
            depth_axis_m=self._validation_depth_axis_m(depth_count=int(counts.numel())),
            depth_dimension=0,
            prefix="val_imgs",
            image_key="average_temperature_absolute_error_vs_en4_by_depth",
            error_label="Mean absolute error vs EN4 (deg C)",
            title="Average validation temperature absolute error vs EN4",
        )

    def _get_ema_callback(self) -> Any | None:
        """Return the active EMA callback, if one is attached to the trainer."""
        try:
            trainer = self.trainer
        except RuntimeError:
            return None
        if trainer is None:
            return None
        for callback in getattr(trainer, "callbacks", []):
            if type(callback).__name__ == "EMA" and hasattr(
                callback, "replace_model_weights"
            ):
                return callback
        return None

    def _validation_depth_axis_m(self, depth_count: int) -> np.ndarray | None:
        """Return the validation dataset depth axis when it matches model output."""
        if self.datamodule is None:
            return None
        candidates = (
            getattr(self.datamodule, "val_dataset", None),
            getattr(self.datamodule, "dataset", None),
        )
        visited: set[int] = set()
        for candidate in candidates:
            dataset = candidate
            while dataset is not None and id(dataset) not in visited:
                visited.add(id(dataset))
                depth_axis = getattr(dataset, "depth_axis_m", None)
                if depth_axis is not None:
                    depth_axis_np = np.asarray(depth_axis, dtype=np.float64).reshape(-1)
                    if int(depth_axis_np.size) == int(depth_count):
                        return depth_axis_np
                # Validation commonly uses torch.utils.data.Subset; its parent
                # dataset owns the physical GLORYS depth coordinates.
                dataset = getattr(dataset, "dataset", None)
        return None

    @staticmethod
    def _suffixed_validation_image_key(base_key: str, suffix: str) -> str:
        """Return validation image key with optional raw/EMA suffix."""
        suffix = str(suffix).strip()
        if not suffix:
            return base_key
        return f"{base_key}_{suffix}"

    def _log_full_reconstruction_metrics(
        self,
        *,
        recon_mse: torch.Tensor,
        recon_l1: torch.Tensor,
        recon_psnr: torch.Tensor,
        recon_ssim: torch.Tensor,
        batch_size: int,
        metric_prefix: str,
        log_default_metrics: bool,
        default_metric_prefix: str = "val",
    ) -> None:
        """Log validation reconstruction metrics under configured prefixes."""
        metric_prefixes = [metric_prefix]
        if log_default_metrics and metric_prefix != default_metric_prefix:
            metric_prefixes.append(default_metric_prefix)

        for prefix in metric_prefixes:
            self.log(
                f"{prefix}/recon_mse_full_recon",
                recon_mse,
                on_step=False,
                on_epoch=True,
                prog_bar=(prefix == "val"),
                logger=True,
                sync_dist=True,
                batch_size=batch_size,
            )
            self.log(
                f"{prefix}/recon_l1_full_recon",
                recon_l1,
                on_step=False,
                on_epoch=True,
                prog_bar=(prefix == "val"),
                logger=True,
                sync_dist=True,
                batch_size=batch_size,
            )
            self.log(
                f"{prefix}/recon_psnr_full_recon",
                recon_psnr,
                on_step=False,
                on_epoch=True,
                prog_bar=(prefix == "val"),
                logger=True,
                sync_dist=True,
                batch_size=batch_size,
            )
            self.log(
                f"{prefix}/recon_ssim_full_recon",
                recon_ssim,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=True,
                batch_size=batch_size,
            )

    def _compute_full_reconstruction_metrics(
        self,
        *,
        prediction_denorm: torch.Tensor,
        target_denorm: torch.Tensor,
        eval_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute full-reconstruction MSE, L1, PSNR, and SSIM scalars."""
        metric_zero = torch.zeros(
            (), device=target_denorm.device, dtype=target_denorm.dtype
        )
        if eval_mask is None:
            eval_support = torch.isfinite(prediction_denorm) & torch.isfinite(
                target_denorm
            )
        else:
            eval_support = (
                (eval_mask > 0.5)
                & torch.isfinite(prediction_denorm)
                & torch.isfinite(target_denorm)
            )

        if bool(eval_support.any().item()):
            diff = prediction_denorm - target_denorm
            recon_mse = (diff.pow(2))[eval_support].mean()
            recon_l1 = torch.abs(diff)[eval_support].mean()
        else:
            recon_mse = metric_zero
            recon_l1 = metric_zero
        recon_psnr = metric_zero
        recon_ssim = metric_zero
        # Calculate PSNR over the same supervised support as the loss. SSIM is only
        # computed when an entire band is valid because masked irregular subsets do
        # not define a stable structural-similarity window.
        try:
            from skimage.metrics import (
                peak_signal_noise_ratio,
                structural_similarity,
            )

            y_np = target_denorm.detach().float().cpu().numpy()
            y_hat_np = prediction_denorm.detach().float().cpu().numpy()
            eval_mask_np = (
                (eval_mask > 0.5).detach().cpu().numpy()
                if eval_mask is not None
                else None
            )
            if y_np.ndim == 2:
                y_np = y_np[None, None, ...]
                y_hat_np = y_hat_np[None, None, ...]
                if eval_mask_np is not None:
                    eval_mask_np = eval_mask_np[None, None, ...]
            elif y_np.ndim == 3:
                y_np = y_np[:, None, ...]
                y_hat_np = y_hat_np[:, None, ...]
                if eval_mask_np is not None:
                    eval_mask_np = eval_mask_np[:, None, ...]
            psnr_vals: list[float] = []
            ssim_vals: list[float] = []
            for sample_idx in range(y_np.shape[0]):
                for band_idx in range(y_np.shape[1]):
                    y_band = y_np[sample_idx, band_idx]
                    y_hat_band = y_hat_np[sample_idx, band_idx]
                    if eval_mask_np is not None:
                        band_mask = eval_mask_np[sample_idx, band_idx] > 0.5
                    else:
                        band_mask = np.isfinite(y_band) & np.isfinite(y_hat_band)
                    if not np.any(band_mask):
                        continue
                    y_band_valid = y_band[band_mask]
                    y_hat_band_valid = y_hat_band[band_mask]
                    data_range = float(y_band_valid.max() - y_band_valid.min())
                    if data_range <= 0.0:
                        continue
                    psnr_vals.append(
                        float(
                            peak_signal_noise_ratio(
                                y_band_valid,
                                y_hat_band_valid,
                                data_range=data_range,
                            )
                        )
                    )
                    if bool(np.all(band_mask)):
                        ssim_vals.append(
                            float(
                                structural_similarity(
                                    y_band, y_hat_band, data_range=data_range
                                )
                            )
                        )
            if psnr_vals:
                recon_psnr = torch.tensor(
                    float(sum(psnr_vals) / len(psnr_vals)),
                    device=target_denorm.device,
                    dtype=target_denorm.dtype,
                )
            if ssim_vals:
                recon_ssim = torch.tensor(
                    float(sum(ssim_vals) / len(ssim_vals)),
                    device=target_denorm.device,
                    dtype=target_denorm.dtype,
                )
        except Exception:
            # Keep placeholder zeros so every rank still emits the same metric keys.
            pass
        return recon_mse, recon_l1, recon_psnr, recon_ssim

    @torch.no_grad()
    def _run_single_image_full_reconstruction_for_current_weights(
        self,
        *,
        metric_prefix: str = "val",
        image_key_suffix: str = "",
        log_default_metrics: bool = True,
        log_common_metrics: bool = True,
        log_profile: bool = True,
        log_denoise: bool = True,
    ) -> None:
        # Expensive diagnostic path: run full reverse diffusion only once per validation
        # on a small cached validation mini-batch.
        """Run and log one cached full-reconstruction validation example."""
        if self._cached_val_example is None:
            if log_default_metrics:
                self._log_full_reconstruction_placeholders()
            return

        try:
            cached = self._cached_val_example
            x = cached["x"]
            y = cached["y"]
            eo = cached.get("eo")
            x_valid_mask = cached.get("x_valid_mask")
            y_valid_mask = cached.get("y_valid_mask")
            land_mask = cached.get("land_mask")
            coords = cached.get("coords")
            date = cached.get("date")
            target = x if self.ambient_occlusion_enabled else y
            denoise_samples: list[tuple[int, torch.Tensor]] = []
            sampler_for_val = None
            total_steps = 0
            pred_batch: dict[str, Any] = {
                "x": x,
                "eo": eo,
                "x_valid_mask": x_valid_mask,
                "y_valid_mask": y_valid_mask,
                "land_mask": land_mask,
                "coords": coords,
                "date": date,
                "sampler": self.val_sampler,
                "wet_mask": cached.get("wet_mask"),
                "climatology": cached.get("climatology"),
            }
            if self.predicts_salinity:
                pred_batch.update(
                    {
                        "x_salinity": cached.get("x_salinity"),
                        "x_salinity_valid_mask": cached.get("x_salinity_valid_mask"),
                        "y_salinity_valid_mask": cached.get("y_salinity_valid_mask"),
                        "wet_mask_salinity": cached.get("wet_mask_salinity"),
                        "climatology_salinity": cached.get("climatology_salinity"),
                    }
                )
            if self.log_intermediates:
                sampler_for_val = (
                    self.val_sampler
                    if self.val_sampler is not None
                    else self.model.sampler
                )
                total_steps = int(sampler_for_val.num_timesteps)
                denoise_capture_steps = build_evenly_spaced_capture_steps(
                    total_steps=total_steps,
                    num_frames=16,
                )
                pred_batch["return_intermediates"] = True
                pred_batch["intermediate_step_indices"] = denoise_capture_steps

            # Use Lightning's inference path for full-validation reconstruction.
            pred = self.predict_step(pred_batch, batch_idx=0)
            primary_field = (
                "temperature"
                if "temperature" in self.output_fields
                else self.output_fields[0]
            )
            y_hat = pred.get(f"y_hat_{primary_field}", pred["y_hat"])
            y_hat_denorm = pred["y_hat_denorm"]
            y_hat_denorm_for_plot = pred.get("y_hat_denorm_for_plot", y_hat_denorm)
            further_valid_mask = pred.get("further_valid_mask")
            salinity_further_valid_mask = further_valid_mask
            if self.predicts_salinity and further_valid_mask is not None:
                split_further_valid_mask = self._split_output_tensor(
                    further_valid_mask, pred_batch
                )
                further_valid_mask = split_further_valid_mask[primary_field]
                salinity_further_valid_mask = split_further_valid_mask.get("salinity")
            denoise_samples = self._split_prediction_samples(
                pred["denoise_samples"], pred_batch
            )
            x0_denoise_samples = self._split_prediction_samples(
                pred.get("x0_denoise_samples", []), pred_batch
            )

            # Denormalize data channels only (masks stay in 0/1 space).
            if primary_field == "salinity":
                x = cached["x_salinity"]
                y = cached["y_salinity"]
                x_valid_mask = cached.get("x_salinity_valid_mask")
                y_valid_mask = cached.get("y_salinity_valid_mask")
                glorys_reference = cached.get("y_salinity_glorys")
                glorys_reference_valid_mask = cached.get("y_salinity_glorys_valid_mask")
                if glorys_reference is None:
                    glorys_reference = y
                if glorys_reference_valid_mask is None:
                    glorys_reference_valid_mask = y_valid_mask
                target = x if self.ambient_occlusion_enabled else y
                x_denorm = salinity_normalize(mode="denorm", tensor=x)
                y_denorm = salinity_normalize(mode="denorm", tensor=y)
                glorys_reference_denorm = salinity_normalize(
                    mode="denorm", tensor=glorys_reference
                )
                target_denorm = salinity_normalize(mode="denorm", tensor=target)
            else:
                glorys_reference = cached.get("y_glorys")
                glorys_reference_valid_mask = cached.get("y_glorys_valid_mask")
                if glorys_reference is None:
                    glorys_reference = y
                if glorys_reference_valid_mask is None:
                    glorys_reference_valid_mask = y_valid_mask
                x_denorm = temperature_normalize(mode="denorm", tensor=x)
                y_denorm = temperature_normalize(mode="denorm", tensor=y)
                glorys_reference_denorm = temperature_normalize(
                    mode="denorm", tensor=glorys_reference
                )
                target_denorm = temperature_normalize(mode="denorm", tensor=target)
            eo_denorm = None
            if eo is not None:
                # New checkpoints order surface channels as SST, SSS, ADT. Keep
                # legacy one-channel checkpoints readable in validation plots.
                eo_primary = (
                    eo[:, 1:2]
                    if (primary_field == "salinity" and int(eo.size(1)) >= 3)
                    else eo[:, :1]
                )
                eo_denorm = (
                    salinity_normalize(mode="denorm", tensor=eo_primary)
                    if primary_field == "salinity"
                    else temperature_normalize(mode="denorm", tensor=eo_primary)
                )
            eval_mask = self._build_task_supervision_mask(
                reference=target_denorm,
                x_valid_mask=x_valid_mask,
                y_valid_mask=y_valid_mask,
            )
            generated_profile_mask: torch.Tensor | None = None
            if x_valid_mask is not None and y_valid_mask is not None:
                x_mask_bool = x_valid_mask > 0.5
                y_mask_bool = y_valid_mask > 0.5
                if self.ambient_occlusion_enabled:
                    if further_valid_mask is not None:
                        # Ambient plots should highlight the supervised support that was
                        # withheld from the model, not the originally observed x support.
                        generated_profile_mask = (
                            x_mask_bool & y_mask_bool & ~(further_valid_mask > 0.5)
                        )
                else:
                    # Standard runs should plot valid y pixels that were never
                    # available to the model through sparse ARGO conditioning.
                    generated_profile_mask = y_mask_bool & ~x_mask_bool
            y_denorm_masked = self._apply_postprocess_invalid_to_nan(
                y_denorm, y_valid_mask
            )
            glorys_reference_denorm_masked = self._apply_postprocess_invalid_to_nan(
                glorys_reference_denorm, glorys_reference_valid_mask
            )
            target_denorm_masked = self._apply_postprocess_invalid_to_nan(
                target_denorm, eval_mask
            )
            salinity_log_payload: dict[str, torch.Tensor | None] | None = None
            if (
                self.predicts_salinity
                and "temperature" in self.output_fields
                and pred.get("y_hat_salinity_denorm") is not None
                and cached.get("x_salinity") is not None
                and cached.get("y_salinity") is not None
            ):
                x_salinity = cached["x_salinity"]
                y_salinity = cached["y_salinity"]
                x_salinity_valid_mask = cached.get("x_salinity_valid_mask")
                y_salinity_valid_mask = cached.get("y_salinity_valid_mask")
                target_salinity = (
                    x_salinity if self.ambient_occlusion_enabled else y_salinity
                )
                x_salinity_denorm = salinity_normalize(mode="denorm", tensor=x_salinity)
                y_salinity_denorm = salinity_normalize(mode="denorm", tensor=y_salinity)
                target_salinity_denorm = salinity_normalize(
                    mode="denorm", tensor=target_salinity
                )
                salinity_eval_mask = self._build_task_supervision_mask(
                    reference=target_salinity_denorm,
                    x_valid_mask=x_salinity_valid_mask,
                    y_valid_mask=y_salinity_valid_mask,
                )
                y_salinity_denorm_masked = self._apply_postprocess_invalid_to_nan(
                    y_salinity_denorm, y_salinity_valid_mask
                )
                target_salinity_denorm_masked = self._apply_postprocess_invalid_to_nan(
                    target_salinity_denorm, salinity_eval_mask
                )
                generated_salinity_profile_mask: torch.Tensor | None = None
                if (
                    x_salinity_valid_mask is not None
                    and y_salinity_valid_mask is not None
                ):
                    x_salinity_mask_bool = x_salinity_valid_mask > 0.5
                    y_salinity_mask_bool = y_salinity_valid_mask > 0.5
                    if self.ambient_occlusion_enabled:
                        if salinity_further_valid_mask is not None:
                            generated_salinity_profile_mask = (
                                x_salinity_mask_bool
                                & y_salinity_mask_bool
                                & ~(salinity_further_valid_mask > 0.5)
                            )
                    else:
                        generated_salinity_profile_mask = (
                            y_salinity_mask_bool & ~x_salinity_mask_bool
                        )
                salinity_log_payload = {
                    "x_denorm": x_salinity_denorm,
                    "y_denorm_masked": y_salinity_denorm_masked,
                    "target_denorm": target_salinity_denorm,
                    "target_denorm_masked": target_salinity_denorm_masked,
                    "eval_mask": salinity_eval_mask,
                    "y_hat_denorm": pred["y_hat_salinity_denorm"],
                    "y_hat_denorm_for_plot": pred.get(
                        "y_hat_salinity_denorm_for_plot",
                        pred["y_hat_salinity_denorm"],
                    ),
                    "valid_mask": x_salinity_valid_mask,
                    "candidate_mask": generated_salinity_profile_mask,
                }

            recon_batch_size = int(target_denorm.size(0))
            metric_eval_mask = self._mask_eval_support_with_land(
                eval_mask,
                land_mask,
                reference=target_denorm,
                mask_name="land_mask",
            )
            recon_mse, recon_l1, recon_psnr, recon_ssim = (
                self._compute_full_reconstruction_metrics(
                    prediction_denorm=y_hat_denorm,
                    target_denorm=target_denorm,
                    eval_mask=metric_eval_mask,
                )
            )
            salinity_recon_metrics = None
            if salinity_log_payload is not None:
                salinity_metric_eval_mask = self._mask_eval_support_with_land(
                    salinity_log_payload["eval_mask"],
                    land_mask,
                    reference=salinity_log_payload["target_denorm"],
                    mask_name="land_mask",
                )
                salinity_recon_metrics = self._compute_full_reconstruction_metrics(
                    prediction_denorm=salinity_log_payload["y_hat_denorm"],
                    target_denorm=salinity_log_payload["target_denorm"],
                    eval_mask=salinity_metric_eval_mask,
                )
        except Exception as exc:
            warnings.warn(
                "Full validation reconstruction failed; logging placeholder metrics "
                f"instead. Error: {exc}",
                stacklevel=2,
            )
            if log_default_metrics:
                self._log_full_reconstruction_placeholders()
            else:
                placeholder_scalar = torch.zeros(
                    (), device=self.device, dtype=torch.float32
                )
                self._log_full_reconstruction_metrics(
                    recon_mse=placeholder_scalar,
                    recon_l1=placeholder_scalar,
                    recon_psnr=placeholder_scalar,
                    recon_ssim=placeholder_scalar,
                    batch_size=1,
                    metric_prefix=metric_prefix,
                    log_default_metrics=False,
                )
            return

        self._log_full_reconstruction_metrics(
            recon_mse=recon_mse,
            recon_l1=recon_l1,
            recon_psnr=recon_psnr,
            recon_ssim=recon_ssim,
            batch_size=recon_batch_size,
            metric_prefix=metric_prefix,
            log_default_metrics=log_default_metrics,
        )
        if salinity_recon_metrics is not None:
            salinity_metric_prefix = "val_salinity"
            if image_key_suffix:
                salinity_metric_prefix = f"val_salinity_{image_key_suffix}"
            self._log_full_reconstruction_metrics(
                recon_mse=salinity_recon_metrics[0],
                recon_l1=salinity_recon_metrics[1],
                recon_psnr=salinity_recon_metrics[2],
                recon_ssim=salinity_recon_metrics[3],
                batch_size=recon_batch_size,
                metric_prefix=salinity_metric_prefix,
                log_default_metrics=log_default_metrics,
                default_metric_prefix="val_salinity",
            )
        if log_common_metrics:
            self._log_validation_triplet_stats(
                x=x_denorm, y=target_denorm_masked, y_hat=y_hat_denorm
            )
            self._log_common_batch_stats(
                y_hat_denorm,
                prefix="val_pred",
                batch_size=recon_batch_size,
                on_step=False,
                on_epoch=True,
            )
            self._log_common_batch_stats(
                target_denorm_masked,
                prefix="val_target",
                batch_size=recon_batch_size,
                on_step=False,
                on_epoch=True,
            )
            if salinity_log_payload is not None:
                self._log_validation_triplet_stats(
                    x=salinity_log_payload["x_denorm"],
                    y=salinity_log_payload["target_denorm_masked"],
                    y_hat=salinity_log_payload["y_hat_denorm"],
                    prefix="val_salinity_triplet",
                )
                self._log_common_batch_stats(
                    salinity_log_payload["y_hat_denorm"],
                    prefix="val_salinity_pred",
                    batch_size=recon_batch_size,
                    on_step=False,
                    on_epoch=True,
                )
                self._log_common_batch_stats(
                    salinity_log_payload["target_denorm_masked"],
                    prefix="val_salinity_target",
                    batch_size=recon_batch_size,
                    on_step=False,
                    on_epoch=True,
                )
        primary_is_salinity = primary_field == "salinity"
        primary_plot_unit = "salinity" if primary_is_salinity else "temperature"
        primary_cmap = PLOT_SALINITY_CMAP if primary_is_salinity else PLOT_CMAP
        primary_error_metric_prefix = (
            "val_salinity_absolute_band_error"
            if primary_is_salinity
            else "val_absolute_band_error"
        )
        primary_error_metric_unit = "psu" if primary_is_salinity else "deg"
        primary_error_metric_label = "L1 (PSU)" if primary_is_salinity else "L1 (deg)"
        primary_error_metric_title = (
            "Generated-Pixel Salinity L1 by Band"
            if primary_is_salinity
            else "Generated-Pixel L1 by Band"
        )
        primary_profile_x_label = (
            "Salinity (PSU)" if primary_is_salinity else "Temperature (deg C)"
        )

        # This is the one expensive full reconstruction for this validation run.
        log_wandb_conditional_reconstruction_grid(
            logger=self.logger,
            x=x_denorm,
            y=y_denorm_masked,
            eo=eo_denorm,
            y_hat=y_hat_denorm_for_plot,
            y_target=target_denorm_masked,
            valid_mask=x_valid_mask,
            land_mask=land_mask,
            prefix="val_imgs",
            image_key=self._suffixed_validation_image_key(
                "x_y_full_reconstruction",
                image_key_suffix,
            ),
            cmap=primary_cmap,
            show_valid_mask_panel=False,
            plot_unit=primary_plot_unit,
            error_metric_prefix=primary_error_metric_prefix,
            error_metric_unit=primary_error_metric_unit,
            error_metric_label=primary_error_metric_label,
            error_metric_title=primary_error_metric_title,
        )
        if salinity_log_payload is not None:
            log_wandb_conditional_reconstruction_grid(
                logger=self.logger,
                x=salinity_log_payload["x_denorm"],
                y=salinity_log_payload["y_denorm_masked"],
                y_hat=salinity_log_payload["y_hat_denorm_for_plot"],
                y_target=salinity_log_payload["target_denorm_masked"],
                valid_mask=salinity_log_payload["valid_mask"],
                land_mask=land_mask,
                prefix="val_salinity_imgs",
                image_key=self._suffixed_validation_image_key(
                    "salinity_full_reconstruction",
                    image_key_suffix,
                ),
                cmap=PLOT_SALINITY_CMAP,
                show_valid_mask_panel=False,
                plot_unit="salinity",
                error_metric_prefix="val_salinity_absolute_band_error",
                error_metric_unit="psu",
                error_metric_label="L1 (PSU)",
                error_metric_title="Generated-Pixel Salinity L1 by Band",
            )
        if log_profile:
            log_wandb_glorys_profile_comparison(
                logger=self.logger,
                x=x_denorm,
                y_hat=y_hat_denorm_for_plot,
                y_target=glorys_reference_denorm_masked,
                supervision_target=target_denorm_masked,
                conditioning_mask=x_valid_mask,
                candidate_mask=generated_profile_mask,
                prefix="val_imgs",
                image_key=self._suffixed_validation_image_key(
                    "glorys_full_profile_comparison",
                    image_key_suffix,
                ),
                sample_idx=0,
                profile_x_label=primary_profile_x_label,
                depth_axis_m=self._validation_depth_axis_m(
                    depth_count=int(y_hat_denorm_for_plot.size(1))
                ),
            )
            depth_axis_m = self._validation_depth_axis_m(
                depth_count=int(y_hat_denorm_for_plot.size(1))
            )
            log_wandb_average_depth_profiles(
                logger=self.logger,
                profiles={
                    "Prediction": torch.where(
                        torch.isfinite(target_denorm_masked),
                        y_hat_denorm_for_plot,
                        torch.full_like(y_hat_denorm_for_plot, float("nan")),
                    ),
                    "GLORYS / supervision target": target_denorm_masked,
                },
                depth_axis_m=depth_axis_m,
                prefix="val_imgs",
                image_key=self._suffixed_validation_image_key(
                    f"average_{primary_field}_profile_by_depth",
                    image_key_suffix,
                ),
                value_label=primary_profile_x_label,
                title=f"Average validation profile: {primary_field}",
            )
            if salinity_log_payload is not None:
                log_wandb_average_depth_profiles(
                    logger=self.logger,
                    profiles={
                        "Prediction": torch.where(
                            torch.isfinite(
                                salinity_log_payload["target_denorm_masked"]
                            ),
                            salinity_log_payload["y_hat_denorm_for_plot"],
                            torch.full_like(
                                salinity_log_payload["y_hat_denorm_for_plot"],
                                float("nan"),
                            ),
                        ),
                        "GLORYS / supervision target": salinity_log_payload[
                            "target_denorm_masked"
                        ],
                    },
                    depth_axis_m=depth_axis_m,
                    prefix="val_salinity_imgs",
                    image_key=self._suffixed_validation_image_key(
                        "average_salinity_profile_by_depth",
                        image_key_suffix,
                    ),
                    value_label="Salinity (PSU)",
                    title="Average validation profile: salinity",
                )
        if log_denoise and self.log_intermediates and sampler_for_val is not None:
            log_wandb_denoise_timestep_grid(
                logger=self.logger,
                denoise_samples=denoise_samples,
                mae_samples=x0_denoise_samples,
                total_steps=total_steps,
                sampler=sampler_for_val,
                conditioning_image=x,
                ground_truth=target,
                valid_mask=x_valid_mask,
                land_mask=land_mask,
                prefix="val_imgs",
                cmap=primary_cmap,
                plot_unit=primary_plot_unit,
            )
        # Drop local tensor refs from this heavy validation path promptly.
        del recon_mse, y_hat, pred, pred_batch, y, x, target
        del target_denorm, y_hat_denorm, y_hat_denorm_for_plot, x_denorm, eo_denorm
        del glorys_reference, glorys_reference_denorm
        del glorys_reference_denorm_masked, glorys_reference_valid_mask
        gc.collect()

    def _run_single_image_full_reconstruction_and_log(self) -> None:
        """Log full validation reconstructions, including raw and EMA variants."""
        if self._cached_val_example is None:
            self._log_full_reconstruction_placeholders()
            return

        ema_callback = self._get_ema_callback()
        if ema_callback is None or not bool(
            getattr(ema_callback, "ema_initialized", False)
        ):
            self._run_single_image_full_reconstruction_for_current_weights()
            return

        evaluate_with_ema = bool(
            getattr(ema_callback, "evaluate_ema_weights_instead", False)
        )
        ema_was_applied = bool(getattr(ema_callback, "weights_are_applied", False))

        if ema_was_applied:
            ema_callback.restore_original_weights(self)
        try:
            self._run_single_image_full_reconstruction_for_current_weights(
                metric_prefix="val_standard",
                image_key_suffix="standard",
                log_default_metrics=not evaluate_with_ema,
                log_common_metrics=not evaluate_with_ema,
                log_profile=True,  # reuse this reconstruction for raw-weight profile plots
                log_denoise=not evaluate_with_ema,
            )
        finally:
            if ema_was_applied:
                ema_callback.replace_model_weights(self)

        ema_applied_before_ema_log = bool(
            getattr(ema_callback, "weights_are_applied", False)
        )
        if not ema_applied_before_ema_log:
            ema_callback.replace_model_weights(self)
        try:
            self._run_single_image_full_reconstruction_for_current_weights(
                metric_prefix="val_ema",
                image_key_suffix="ema",
                log_default_metrics=evaluate_with_ema,
                log_common_metrics=evaluate_with_ema,
                log_profile=True,  # both weight sets get plots without extra sampling
                log_denoise=evaluate_with_ema,
            )
        finally:
            if not ema_applied_before_ema_log:
                ema_callback.restore_original_weights(self)

    def on_validation_epoch_end(self) -> None:
        # Run one full-reconstruction pass after cheap validation metrics are accumulated.
        """Log full reconstructions after validation metrics are accumulated."""
        if not self.full_reconstruction_logging_enabled:
            self._cached_val_example = None
            return
        if (
            self.trainer is not None
            and self.trainer.sanity_checking
            and self.skip_full_reconstruction_in_sanity_check
        ):
            self._log_full_reconstruction_placeholders()
            self._cached_val_example = None
            return
        self._run_single_image_full_reconstruction_and_log()
        self._log_all_validation_en4_errors()
        self._cached_val_example = None

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        """Compute training step and return the result.

        Args:
            batch (dict[str, Any]): Input value.
            batch_idx (int): Zero-based index for selecting a sample or batch.

        Returns:
            torch.Tensor: Tensor output produced by this call.
        """
        model_batch = self._prepare_model_batch_tensors(batch, include_y=True)
        x = model_batch["x"]
        y = model_batch["y"]
        eo = batch.get("eo")
        valid_mask = model_batch["x_valid_mask"]
        y_valid_mask = model_batch["y_valid_mask"]
        land_mask = batch.get("land_mask")
        coords = batch.get("coords")
        date = batch.get("date")
        condition_x = x
        condition_valid_mask = valid_mask
        original_valid_mask = valid_mask
        further_valid_mask: torch.Tensor | None = None
        apply_further_corruption_to_noisy_branch = False
        if self.ambient_occlusion_enabled:
            further_valid_mask = self._build_ambient_further_valid_mask(
                valid_mask, reference=x
            )
            if further_valid_mask is None:
                raise RuntimeError(
                    "ambient_occlusion.enabled=true requires batch['x_valid_mask']."
                )
            condition_x = x * further_valid_mask
            condition_valid_mask = further_valid_mask
            apply_further_corruption_to_noisy_branch = (
                self.ambient_apply_to_noisy_branch
            )

        # Standard mode reconstructs y over y_valid_mask. Ambient mode reconstructs the
        # original x support, but only at depths where y/GLORYS is valid.
        target = x if self.ambient_occlusion_enabled else y
        loss_weight = self._prepare_dense_supervision_weight(batch)
        loss_mask = self._build_task_supervision_mask(
            reference=target,
            x_valid_mask=valid_mask,
            y_valid_mask=y_valid_mask,
        )
        wet_mask, background = self._prepare_depth_context(batch, x)
        condition_x, condition_valid_mask = self._restrict_condition_to_wet_domain(
            condition_x, condition_valid_mask, wet_mask
        )
        condition_x = self._subtract_background(
            condition_x, condition_valid_mask, background
        )
        model_condition = self._prepare_condition_for_model(
            condition_x,
            condition_valid_mask,
            eo=eo,
            land_mask=land_mask,
            **(
                {"wet_mask": wet_mask, "background": background}
                if wet_mask is not None or background is not None
                else {}
            ),
        )
        target_t = self.input_T(target)
        diffusion_target = self._subtract_background(
            target_t,
            valid_mask if self.ambient_occlusion_enabled else y_valid_mask,
            background,
        )
        # Log target and condition stats in the exact space seen by diffusion.
        self._log_pre_diffusion_stats(
            diffusion_target, prefix="train_target", batch_size=int(target.size(0))
        )
        self._log_pre_diffusion_stats(
            model_condition, prefix="train_condition", batch_size=int(target.size(0))
        )
        if self.predicts_salinity:
            salinity_target = self._split_output_tensor(target, batch)["salinity"]
            salinity_condition = self._split_output_tensor(condition_x, batch)[
                "salinity"
            ]
            self._log_pre_diffusion_stats(
                salinity_target,
                prefix="train_salinity_target",
                batch_size=int(target.size(0)),
            )
            self._log_pre_diffusion_stats(
                salinity_condition,
                prefix="train_salinity_condition",
                batch_size=int(target.size(0)),
            )
        self._log_coastal_loss_stats(
            prefix="train",
            reference=target_t,
            loss_mask=loss_mask,
            land_mask=land_mask,
            batch_size=int(target.size(0)),
        )
        # Conditional p_loss uses x as context while learning selected denoising target.
        loss_result = self.model.p_loss(
            diffusion_target,
            model_condition,
            wet_mask=wet_mask if self.mask_diffusion_with_wet_mask else None,
            loss_mask=loss_mask,
            loss_weight=loss_weight,
            mask_loss=self.mask_loss_with_valid_pixels,
            further_valid_mask=further_valid_mask,
            land_mask=land_mask,
            **self._coastal_loss_kwargs(),
            apply_further_corruption_to_noisy_branch=apply_further_corruption_to_noisy_branch,
            coord=coords,
            date=date,
            return_context=self.ocean_loss.any_extra_enabled(),
        )
        if isinstance(loss_result, tuple):
            loss_ambient, diffusion_context = loss_result
            if background is not None:
                # Auxiliary terms still see absolute fields; the existing loss is unchanged.
                diffusion_context["x0_pred"] = diffusion_context["x0_pred"] + background
        else:
            loss_ambient = loss_result
            diffusion_context = None
        loss = self._combine_and_log_ocean_losses(
            prefix="train",
            loss_ambient=loss_ambient,
            diffusion_context=diffusion_context,
            target=target_t,
            model_batch=model_batch,
            land_mask=land_mask,
            on_step=True,
            on_epoch=True,
        )

        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
            batch_size=target.size(0),
        )

        if self.ambient_occlusion_enabled and further_valid_mask is not None:
            observed_fraction_original = self._observed_fraction(original_valid_mask)
            observed_fraction_further = self._observed_fraction(further_valid_mask)
            drop_denom = torch.clamp(observed_fraction_original, min=1e-8)
            further_drop_fraction = (
                torch.clamp(
                    observed_fraction_original - observed_fraction_further, min=0.0
                )
                / drop_denom
            )
            self.log(
                "train/ambient_further_drop_fraction",
                further_drop_fraction,
                on_step=True,
                on_epoch=False,
                logger=True,
                sync_dist=True,
                batch_size=target.size(0),
            )
            self.log(
                "train/ambient_observed_fraction_original",
                observed_fraction_original,
                on_step=True,
                on_epoch=False,
                logger=True,
                sync_dist=True,
                batch_size=target.size(0),
            )
            self.log(
                "train/ambient_observed_fraction_further",
                observed_fraction_further,
                on_step=True,
                on_epoch=False,
                logger=True,
                sync_dist=True,
                batch_size=target.size(0),
            )

        if self.wandb_verbose and self.global_step % self.log_stats_every_n_steps == 0:
            masked_fraction = self._masked_fraction(original_valid_mask)
            observed_argo_pixels = average_observed_argo_pixels_per_image(
                original_valid_mask
            )
            self.log(
                "train/masked_fraction",
                masked_fraction,
                on_step=True,
                on_epoch=False,
                logger=True,
                batch_size=target.size(0),
            )
            self.log(
                "train/argo_observed_pixels_per_image",
                observed_argo_pixels,
                on_step=True,
                on_epoch=False,
                logger=True,
                batch_size=target.size(0),
            )

        self._log_common_batch_stats(
            target, prefix="train", batch_size=int(target.size(0))
        )
        if self.predicts_salinity:
            self._log_common_batch_stats(
                self._split_output_tensor(target, batch)["salinity"],
                prefix="train_salinity",
                batch_size=int(target.size(0)),
            )
        return loss

    def validation_step(
        self, batch: dict[str, Any], batch_idx: int, dataloader_idx: int = 0
    ) -> Any:
        """Compute validation step and return the result.

        Args:
            batch (dict[str, Any]): Input value.
            batch_idx (int): Zero-based index for selecting a sample or batch.

        Returns:
            torch.Tensor: Tensor output produced by this call.
        """
        if bool(batch.get("_en4_candidate_eval", False)):
            return self.predict_step(batch, batch_idx=batch_idx)
        model_batch = self._prepare_model_batch_tensors(batch, include_y=True)
        x = model_batch["x"]
        y = model_batch["y"]
        eo = batch.get("eo")
        valid_mask = model_batch["x_valid_mask"]
        y_valid_mask = model_batch["y_valid_mask"]
        land_mask = batch.get("land_mask")
        coords = batch.get("coords")
        date = batch.get("date")
        condition_x = x
        condition_valid_mask = valid_mask
        original_valid_mask = valid_mask
        further_valid_mask: torch.Tensor | None = None
        apply_further_corruption_to_noisy_branch = False
        if self.ambient_occlusion_enabled:
            further_valid_mask = self._build_ambient_further_valid_mask(
                valid_mask, reference=x
            )
            if further_valid_mask is None:
                raise RuntimeError(
                    "ambient_occlusion.enabled=true requires batch['x_valid_mask']."
                )
            condition_x = x * further_valid_mask
            condition_valid_mask = further_valid_mask
            apply_further_corruption_to_noisy_branch = (
                self.ambient_apply_to_noisy_branch
            )

        # Keep validation aligned with training: standard mode uses y_valid_mask over y,
        # ambient mode uses x_valid_mask ∩ y_valid_mask over the x target.
        target = x if self.ambient_occlusion_enabled else y
        loss_weight = self._prepare_dense_supervision_weight(batch)
        loss_mask = self._build_task_supervision_mask(
            reference=target,
            x_valid_mask=valid_mask,
            y_valid_mask=y_valid_mask,
        )
        wet_mask, background = self._prepare_depth_context(batch, x)
        condition_x, condition_valid_mask = self._restrict_condition_to_wet_domain(
            condition_x, condition_valid_mask, wet_mask
        )
        condition_x = self._subtract_background(
            condition_x, condition_valid_mask, background
        )
        model_condition = self._prepare_condition_for_model(
            condition_x,
            condition_valid_mask,
            eo=eo,
            land_mask=land_mask,
            **(
                {"wet_mask": wet_mask, "background": background}
                if wet_mask is not None or background is not None
                else {}
            ),
        )
        target_t = self.input_T(target)
        diffusion_target = self._subtract_background(
            target_t,
            valid_mask if self.ambient_occlusion_enabled else y_valid_mask,
            background,
        )
        # Log target and condition stats in the exact space seen by diffusion.
        self._log_pre_diffusion_stats(
            diffusion_target, prefix="val_target", batch_size=int(target.size(0))
        )
        self._log_pre_diffusion_stats(
            model_condition, prefix="val_condition", batch_size=int(target.size(0))
        )
        if self.predicts_salinity:
            salinity_target = self._split_output_tensor(target, batch)["salinity"]
            salinity_condition = self._split_output_tensor(condition_x, batch)[
                "salinity"
            ]
            self._log_pre_diffusion_stats(
                salinity_target,
                prefix="val_salinity_target",
                batch_size=int(target.size(0)),
            )
            self._log_pre_diffusion_stats(
                salinity_condition,
                prefix="val_salinity_condition",
                batch_size=int(target.size(0)),
            )
        self._log_coastal_loss_stats(
            prefix="val",
            reference=target_t,
            loss_mask=loss_mask,
            land_mask=land_mask,
            batch_size=int(target.size(0)),
        )
        # Same training objective for validation; full reverse-chain recon is logged once
        # at validation end.
        loss_result = self.model.p_loss(
            diffusion_target,
            model_condition,
            wet_mask=wet_mask if self.mask_diffusion_with_wet_mask else None,
            loss_mask=loss_mask,
            loss_weight=loss_weight,
            mask_loss=self.mask_loss_with_valid_pixels,
            further_valid_mask=further_valid_mask,
            land_mask=land_mask,
            **self._coastal_loss_kwargs(),
            apply_further_corruption_to_noisy_branch=apply_further_corruption_to_noisy_branch,
            coord=coords,
            date=date,
            return_context=self.ocean_loss.any_extra_enabled(),
        )
        if isinstance(loss_result, tuple):
            loss_ambient, diffusion_context = loss_result
            if background is not None:
                # Auxiliary terms still see absolute fields; the existing loss is unchanged.
                diffusion_context["x0_pred"] = diffusion_context["x0_pred"] + background
        else:
            loss_ambient = loss_result
            diffusion_context = None
        loss = self._combine_and_log_ocean_losses(
            prefix="val",
            loss_ambient=loss_ambient,
            diffusion_context=diffusion_context,
            target=target_t,
            model_batch=model_batch,
            land_mask=land_mask,
            on_step=False,
            on_epoch=True,
        )

        self.log(
            "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
            batch_size=target.size(0),
        )
        loss_ckpt = torch.nan_to_num(loss.detach(), nan=1e9, posinf=1e9, neginf=1e9)
        self.log(
            "val/loss_ckpt",
            loss_ckpt,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=True,
            batch_size=target.size(0),
        )

        if self.ambient_occlusion_enabled and further_valid_mask is not None:
            observed_fraction_original = self._observed_fraction(original_valid_mask)
            observed_fraction_further = self._observed_fraction(further_valid_mask)
            drop_denom = torch.clamp(observed_fraction_original, min=1e-8)
            further_drop_fraction = (
                torch.clamp(
                    observed_fraction_original - observed_fraction_further, min=0.0
                )
                / drop_denom
            )
            self.log(
                "val/ambient_further_drop_fraction",
                further_drop_fraction,
                on_step=False,
                on_epoch=True,
                logger=True,
                sync_dist=True,
                batch_size=target.size(0),
            )
            self.log(
                "val/ambient_observed_fraction_original",
                observed_fraction_original,
                on_step=False,
                on_epoch=True,
                logger=True,
                sync_dist=True,
                batch_size=target.size(0),
            )
            self.log(
                "val/ambient_observed_fraction_further",
                observed_fraction_further,
                on_step=False,
                on_epoch=True,
                logger=True,
                sync_dist=True,
                batch_size=target.size(0),
            )

        if self.wandb_verbose and self.global_step % self.log_stats_every_n_steps == 0:
            masked_fraction = self._masked_fraction(original_valid_mask)
            observed_argo_pixels = average_observed_argo_pixels_per_image(
                original_valid_mask
            )
            self.log(
                "val/masked_fraction",
                masked_fraction,
                on_step=False,
                on_epoch=True,
                logger=True,
                sync_dist=True,
                batch_size=y.size(0),
            )
            self.log(
                "val/argo_observed_pixels_per_image",
                observed_argo_pixels,
                on_step=False,
                on_epoch=True,
                logger=True,
                sync_dist=True,
                batch_size=y.size(0),
            )

        if (
            self.full_reconstruction_logging_enabled
            and "temperature" in self.output_fields
        ):
            try:
                full_prediction = self.predict_step(batch, batch_idx=batch_idx)
                self._accumulate_validation_en4_errors(batch, full_prediction)
            except Exception as exc:
                warnings.warn(
                    f"All-batch EN4 validation error accumulation failed: {exc}",
                    stacklevel=2,
                )

        if (
            self.full_reconstruction_logging_enabled
            and batch_idx == 0
            and self._cached_val_example is None
        ):
            # Cache raw batch fields so validation-end prediction can re-apply the same
            # temperature/salinity stacking path used by training and validation loss.
            n_cache = min(self.max_full_reconstruction_samples, int(target.size(0)))
            self._cache_validation_batch(batch, n_cache=n_cache)

        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer | dict[str, Any]:
        """Create the optimizer and optional scheduler configuration."""
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.lr,
        )
        if not self.lr_scheduler_enabled:
            return optimizer

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=self.lr_scheduler_mode,
            factor=self.lr_scheduler_factor,
            patience=self.lr_scheduler_patience,
            threshold=self.lr_scheduler_threshold,
            threshold_mode=self.lr_scheduler_threshold_mode,
            cooldown=self.lr_scheduler_cooldown,
            min_lr=self.lr_scheduler_min_lr,
            eps=self.lr_scheduler_eps,
        )
        scheduler_strict = not (
            self.lr_scheduler_interval == "step"
            and self.lr_scheduler_monitor.startswith("val/")
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": self.lr_scheduler_monitor,
                "interval": self.lr_scheduler_interval,
                "frequency": 1,
                # Step-based validation metrics are unavailable before the first
                # validation run; let Lightning skip those early scheduler checks.
                "strict": scheduler_strict,
            },
        }

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: torch.optim.Optimizer,
        optimizer_closure: Any | None = None,
    ) -> None:
        # Keep warmup in optimizer-step space so schedule is stable across epoch lengths.
        """Perform one optimizer step with optional learning-rate warmup.

        Args:
            epoch (int): Step or timestep value.
            batch_idx (int): Zero-based index for selecting a sample or batch.
            optimizer (torch.optim.Optimizer): Optimizer used for parameter updates.
            optimizer_closure (Any | None): Optimizer used for parameter updates.

        Returns:
            None: No value is returned.
        """
        if (
            self.lr_warmup_enabled
            and self.lr_warmup_steps > 0
            and self.global_step < self.lr_warmup_steps
        ):
            warmup_progress = float(self.global_step + 1) / float(self.lr_warmup_steps)
            warmup_factor = (
                self.lr_warmup_start_ratio
                + (1.0 - self.lr_warmup_start_ratio) * warmup_progress
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = float(self.lr) * warmup_factor

        super().optimizer_step(
            epoch=epoch,
            batch_idx=batch_idx,
            optimizer=optimizer,
            optimizer_closure=optimizer_closure,
        )
