from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import yaml

from depth_recon.configs.config_resolver_pixel import (
    apply_config_overrides,
    apply_depth_aware_condition_contract,
    load_pixel_inference_config,
    load_pixel_training_config,
    load_yaml,
    resolve_pixel_scenario,
)
from depth_recon.models.diffusion.PixelDiffusion import PixelDiffusionConditional
from tests.test_argo_geotiff_gridded_dataset import _make_geotiff_dataset
from train import build_dataset


def _minimal_super_config(
    tmp_path: Path, *, scenario: str = "temperature"
) -> dict[str, object]:
    return {
        "scenario": scenario,
        "data": {
            "dataset": {
                "core": {
                    "dataset_variant": "argo_geotiff_gridded",
                    "dataloader_type": "light",
                    "geotiff_root_dir": str(tmp_path / "geotiff_training"),
                    "metadata_cache_dir": str(tmp_path / "cache"),
                },
                "grid": {
                    "tile_size": 2,
                    "resolution_deg": 1.0,
                    "patch_grid_source": "land_mask",
                    "land_mask_path": str(tmp_path / "land_mask.tif"),
                    "patch_stride": 2,
                    "max_land_fraction": 1.0,
                },
                "sampling": {
                    "temporal_window_days": 7,
                    "glorys_var_name": "thetao",
                    "ostia_var_name": "analysed_sst",
                    "eo_source": "ostia",
                    "eo_var_name": "analysed_sst",
                },
                "surface_conditioning": {
                    "sources": ["sst", "sss", "adt"],
                },
                "selection": {
                    "require_argo_for_train": True,
                    "require_argo_for_val": True,
                    "require_argo_for_all": False,
                    "filter_bad_argo_quality": True,
                    "accepted_argo_qc_flags": [1, 2],
                },
                "synthetic_target": {"enabled": False},
                "output": {
                    "return_info": False,
                    "return_coords": True,
                    "include_salinity": False,
                },
                "runtime": {"random_seed": 7, "cache_size": 2},
            },
            "split": {"val_year": 2018, "val_fraction": 0.2},
            "dataloader": {"num_workers": 0, "prefetch_factor": 2, "val_shuffle": True},
        },
        "model": {
            "model_type": "cond_px_dif",
            "depth_channels": 50,
            "resume_checkpoint": False,
            "load_checkpoint_only": False,
            "condition_mask_channels": 1,
            "condition_include_eo": True,
            "condition_use_valid_mask": True,
            "condition_use_land_mask": True,
            "clamp_known_pixels": False,
            "mask_loss_with_valid_pixels": True,
            "parameterization": "x0",
            "log_intermediates": False,
            "ema": {"enabled": False},
            "ambient_occlusion": {"enabled": False},
            "post_process": {
                "gaussian_blur": {"enabled": False, "sigma": 0.75, "kernel_size": 5}
            },
            "coord_conditioning": {"enabled": False, "include_date": False},
            "unet": {"dim": 8, "dim_mults": [1], "with_time_emb": True},
        },
        "inference": {
            "grid": {
                "patch_stride": 96,
                "min_ocean_fraction": 0.05,
                "land_mask_path": str(tmp_path / "land_mask.tif"),
            },
            "dataloader": {"batch_size": 64, "num_workers": 6, "prefetch_factor": 2},
        },
        "training": {
            "training": {
                "lr": 1.0e-4,
                "noise": {
                    "num_timesteps": 2,
                    "schedule": "linear",
                    "beta_start": 1.0e-4,
                    "beta_end": 2.0e-2,
                },
                "validation_sampling": {"sampler": "ddim", "ddim_num_timesteps": 2},
            },
            "trainer": {},
            "wandb": {"verbose": False},
            "dataloader": {"batch_size": 1, "val_batch_size": 1},
            "scheduler": {"reduce_on_plateau": {"enabled": False}},
        },
    }


def _write_yaml(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


class TestPixelConfig(unittest.TestCase):
    def test_depth_aware_contract_derives_channels_and_requires_artifacts(self) -> None:
        model_cfg = {
            "model": {
                "model_type": "cond_px_dif",
                "generated_channels": 4,
                "condition_include_eo": True,
                "condition_eo_channels": 1,
                "condition_use_valid_mask": True,
                "condition_per_depth_valid_mask": True,
                "condition_use_wet_mask": True,
                "climatology_residual": True,
            }
        }
        data_cfg = {
            "dataset": {
                "wet_domain": {"enabled": True},
                "climatology": {"enabled": True, "path": "climatology.npz"},
            }
        }
        apply_depth_aware_condition_contract(model_cfg, data_cfg, set())
        self.assertEqual(model_cfg["model"]["condition_mask_channels"], 4)
        # Observations, depth masks, wet masks, and background each add four channels.
        self.assertEqual(model_cfg["model"]["condition_channels"], 17)

    def test_depth_aware_contract_rejects_missing_wet_or_climatology_inputs(
        self,
    ) -> None:
        base_model = {
            "model": {
                "model_type": "cond_px_dif",
                "generated_channels": 2,
                "condition_use_wet_mask": True,
            }
        }
        with self.assertRaisesRegex(ValueError, "wet-mask"):
            apply_depth_aware_condition_contract(base_model, {"dataset": {}}, set())

        residual_model = {
            "model": {"model_type": "cond_px_dif", "climatology_residual": True}
        }
        with self.assertRaisesRegex(ValueError, "climatology"):
            apply_depth_aware_condition_contract(
                residual_model,
                {"dataset": {"climatology": {"enabled": False}}},
                set(),
            )

    def test_active_pixel_presets_reserve_2016_for_validation(self) -> None:
        """Active presets preserve validation settings and their documented data mode."""
        config_dir = Path("src/depth_recon/configs/px_space")
        config_paths = sorted(config_dir.glob("training_super_config*.yaml"))
        config_paths.append(config_dir / "inference_super_config.yaml")
        ambient_stage_configs = {
            "training_super_config_hpc.yaml",
            "training_super_config_spacehpc_glorys.yaml",
        }
        residual_configs = {
            "training_super_config_spacehpc_residual_corrected.yaml",
            "training_super_config_spacehpc_residual_uncorrected.yaml",
            "training_super_config_spacehpc_residual_corrected_ambient_finetune.yaml",
            "training_super_config_spacehpc_residual_uncorrected_ambient_finetune.yaml",
        }

        for config_path in config_paths:
            with self.subTest(config_path=config_path):
                payload = load_yaml(config_path)
                local_reproduction = config_path.name in {
                    "training_super_config.yaml",
                    "training_super_config_standard.yaml",
                }
                corrected_residual = (
                    config_path.name
                    == "training_super_config_spacehpc_residual_corrected.yaml"
                )
                self.assertEqual(payload["data"]["split"]["val_year"], 2016)
                self.assertTrue(payload["data"]["dataloader"]["val_shuffle"])
                dataset_cfg = payload["data"]["dataset"]
                self.assertEqual(
                    dataset_cfg["selection"]["require_argo_for_train"],
                    config_path.name in ambient_stage_configs
                    or local_reproduction
                    or config_path.name in residual_configs,
                )
                self.assertEqual(
                    dataset_cfg["selection"]["filter_bad_argo_quality"],
                    config_path.name in residual_configs,
                )
                self.assertEqual(
                    dataset_cfg["surface_conditioning"]["sources"],
                    (
                        ["sst", "sss", "adt"]
                        if config_path.name.endswith("_3eo.yaml")
                        else ["sst"]
                    ),
                )
                self.assertEqual(payload["model"]["condition_eo_channels"], 1)
                archive_holdout = payload["training"]["training"]["en4_archive_holdout"]
                self.assertEqual(archive_holdout["batch_size_per_rank"], 16)
                self.assertFalse("holdout_fraction" in archive_holdout)
                self.assertEqual(
                    archive_holdout["profile_split_path"],
                    "src/depth_recon/configs/evaluation/en4_2016_frozen_profile_split.json.gz",
                )
                self.assertTrue(Path(archive_holdout["profile_split_path"]).is_file())
                validation = archive_holdout["validation"]
                test = archive_holdout["test"]
                self.assertEqual(validation["cohort"], "validation")
                self.assertEqual(test["cohort"], "test")
                self.assertTrue(Path(validation["target_profiles_path"]).is_file())
                self.assertTrue(Path(test["target_profiles_path"]).is_file())
                self.assertEqual(validation["sampler"], "ddim")
                self.assertEqual(validation["steps"], 100)
                self.assertEqual(test["sampler"], "ddpm")
                self.assertEqual(test["steps"], 1000)
                self.assertTrue(test["enabled"])
                if config_path.name in residual_configs:
                    italian = payload["training"]["training"]["italian_validation"]
                    self.assertEqual(italian["validation"]["batch_size_per_rank"], 2)
                    self.assertEqual(italian["test"]["batch_size_per_rank"], 2)
                    self.assertEqual(italian["profiles_path"], "hpc_residual/italian/profiles.csv")
                if config_path.name.endswith("_ambient_finetune.yaml"):
                    self.assertTrue(payload["model"]["ambient_occlusion"]["enabled"])
                    self.assertTrue(payload["model"]["load_checkpoint_only"])
                    self.assertIsInstance(payload["model"]["resume_checkpoint"], str)
                    self.assertEqual(payload["training"]["training"]["lr"], 1.0e-5)
                    self.assertIsNone(payload["training"]["wandb"]["run_id"])
                    self.assertEqual(payload["training"]["wandb"]["resume"], "never")
                if config_path.name.startswith("training_"):
                    self.assertFalse(dataset_cfg["finetune_sampling"]["enabled"])
                    validation_sampling = payload["training"]["training"][
                        "validation_sampling"
                    ]
                    self.assertTrue(
                        validation_sampling["full_reconstruction_logging_enabled"]
                    )
                    self.assertGreaterEqual(
                        validation_sampling["max_full_reconstruction_samples"], 1
                    )
                    candidate_eval = payload["training"]["training"][
                        "en4_candidate_eval"
                    ]
                    self.assertEqual(
                        candidate_eval["enabled"],
                        not (
                            local_reproduction or config_path.name in residual_configs
                        ),
                    )
                    self.assertEqual(
                        candidate_eval["candidate_profiles_path"],
                        "instructions/en4_no_spatiotemporal_candidate_profiles.parquet",
                    )
                    self.assertEqual(candidate_eval["holdout_fraction"], 0.2)
                    self.assertEqual(candidate_eval["seed"], 7)
                    self.assertEqual(candidate_eval["min_input_profiles"], 8)
                    self.assertEqual(
                        candidate_eval["image_depths_m"], [0.0, 100.0, 500.0]
                    )
                    self.assertIsNone(candidate_eval["max_patches"])
                    self.assertEqual(candidate_eval["max_profiles_to_plot"], 5)
                    self.assertEqual(candidate_eval["max_patch_images_to_log"], 3)
                    self.assertEqual(candidate_eval["patch_batch_size"], 8)
                    self.assertEqual(
                        payload["training"]["trainer"]["limit_val_batches"], 64
                    )

    def test_super_config_derives_temperature_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            config_path = tmp_path / "super.yaml"
            _write_yaml(
                config_path, _minimal_super_config(tmp_path, scenario="temperature")
            )

            bundle = load_pixel_training_config(
                config_path_value=config_path,
                runtime_config_dir=tmp_path / "runtime",
                write_snapshots=False,
            )

        self.assertEqual(bundle.scenario, "temperature")
        self.assertEqual(bundle.model_cfg["model"]["output_fields"], ["temperature"])
        self.assertEqual(bundle.model_cfg["model"]["generated_channels"], 50)
        self.assertEqual(bundle.model_cfg["model"]["condition_eo_channels"], 1)
        self.assertEqual(bundle.model_cfg["model"]["condition_channels"], 53)
        self.assertFalse(bundle.data_cfg["dataset"]["output"]["include_salinity"])
        self.assertEqual(bundle.data_cfg["dataset"]["sampling"]["eo_source"], "ostia")
        self.assertEqual(
            bundle.data_cfg["dataset"]["sampling"]["eo_var_name"],
            "analysed_sst",
        )
        self.assertEqual(
            bundle.data_cfg["dataset"]["surface_conditioning"]["sources"], ["sst"]
        )

    def test_super_config_derives_salinity_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            config_path = tmp_path / "super.yaml"
            _write_yaml(
                config_path, _minimal_super_config(tmp_path, scenario="salinity")
            )

            bundle = load_pixel_training_config(
                config_path_value=config_path,
                runtime_config_dir=tmp_path / "runtime",
                write_snapshots=False,
            )

        self.assertEqual(bundle.model_cfg["model"]["output_fields"], ["salinity"])
        self.assertEqual(bundle.model_cfg["model"]["generated_channels"], 50)
        self.assertEqual(bundle.model_cfg["model"]["condition_eo_channels"], 1)
        self.assertEqual(bundle.model_cfg["model"]["condition_channels"], 53)
        self.assertEqual(bundle.data_cfg["dataset"]["output"]["fields"], ["salinity"])
        self.assertTrue(bundle.data_cfg["dataset"]["output"]["include_salinity"])
        self.assertEqual(bundle.data_cfg["dataset"]["sampling"]["eo_source"], "sss")
        self.assertEqual(bundle.data_cfg["dataset"]["sampling"]["eo_var_name"], "sos")
        self.assertEqual(
            bundle.data_cfg["dataset"]["surface_conditioning"]["sources"], ["sss"]
        )

    def test_super_config_derives_joint_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            config_path = tmp_path / "super.yaml"
            _write_yaml(config_path, _minimal_super_config(tmp_path, scenario="joint"))

            bundle = load_pixel_training_config(
                config_path_value=config_path,
                runtime_config_dir=tmp_path / "runtime",
                write_snapshots=False,
            )

        self.assertEqual(
            bundle.model_cfg["model"]["output_fields"], ["temperature", "salinity"]
        )
        self.assertEqual(bundle.model_cfg["model"]["generated_channels"], 100)
        self.assertEqual(bundle.model_cfg["model"]["condition_eo_channels"], 1)
        self.assertEqual(bundle.model_cfg["model"]["condition_channels"], 103)
        self.assertEqual(
            bundle.data_cfg["dataset"]["output"]["fields"],
            ["temperature", "salinity"],
        )
        self.assertTrue(bundle.data_cfg["dataset"]["output"]["include_salinity"])

    def test_cli_scenario_overrides_super_config_scenario(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            config_path = tmp_path / "super.yaml"
            _write_yaml(
                config_path, _minimal_super_config(tmp_path, scenario="temperature")
            )

            bundle = load_pixel_training_config(
                config_path_value=config_path,
                scenario_override="joint",
                runtime_config_dir=tmp_path / "runtime",
                write_snapshots=False,
            )

        self.assertEqual(bundle.scenario, "joint")
        self.assertEqual(bundle.model_cfg["model"]["generated_channels"], 100)
        self.assertEqual(bundle.model_cfg["model"]["condition_eo_channels"], 1)

    def test_set_override_applies_after_scenario_derivation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            config_path = tmp_path / "super.yaml"
            _write_yaml(config_path, _minimal_super_config(tmp_path, scenario="joint"))

            bundle = load_pixel_training_config(
                config_path_value=config_path,
                overrides=["model.generated_channels=12"],
                runtime_config_dir=tmp_path / "runtime",
                write_snapshots=False,
            )

        self.assertEqual(
            bundle.model_cfg["model"]["output_fields"], ["temperature", "salinity"]
        )
        self.assertEqual(bundle.model_cfg["model"]["generated_channels"], 12)

    def test_model_batch_size_falls_back_to_dataloader_batch_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            config = _minimal_super_config(tmp_path, scenario="temperature")
            config["training"]["dataloader"]["batch_size"] = 7
            config_path = tmp_path / "super.yaml"
            _write_yaml(config_path, config)

            bundle = load_pixel_training_config(
                config_path_value=config_path,
                overrides=["training.dataloader.batch_size=11"],
                runtime_config_dir=tmp_path / "runtime",
                write_snapshots=False,
            )
            effective_training = load_yaml(bundle.effective_training_config_path)
            model = PixelDiffusionConditional.from_config(
                bundle.effective_model_config_path,
                bundle.effective_data_config_path,
                bundle.effective_training_config_path,
            )

        self.assertNotIn("batch_size", bundle.training_cfg["training"])
        self.assertNotIn("batch_size", effective_training["training"])
        self.assertEqual(bundle.training_cfg["dataloader"]["batch_size"], 11)
        self.assertEqual(model.batch_size, 11)

    def test_selected_scenarios_materialize_expected_training_and_inference_settings(
        self,
    ) -> None:
        expected = {
            "temperature": {
                "fields": ["temperature"],
                "include_salinity": False,
                "generated_channels": 50,
                "condition_channels": 53,
                "eo_source": "ostia",
                "eo_var_name": "analysed_sst",
            },
            "salinity": {
                "fields": ["salinity"],
                "include_salinity": True,
                "generated_channels": 50,
                "condition_channels": 53,
                "eo_source": "sss",
                "eo_var_name": "sos",
            },
            "joint": {
                "fields": ["temperature", "salinity"],
                "include_salinity": True,
                "generated_channels": 100,
                "condition_channels": 103,
                "eo_source": "ostia",
                "eo_var_name": "analysed_sst",
            },
        }
        for selected_scenario, contract in expected.items():
            with self.subTest(selected_scenario=selected_scenario):
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_path = Path(tmpdir)
                    config_path = tmp_path / "super.yaml"
                    _write_yaml(
                        config_path,
                        _minimal_super_config(tmp_path, scenario="temperature"),
                    )

                    training_bundle = load_pixel_training_config(
                        config_path_value=config_path,
                        scenario_override=selected_scenario,
                        runtime_config_dir=tmp_path / "training_runtime",
                        write_snapshots=False,
                    )
                    inference_bundle = load_pixel_inference_config(
                        config_path_value=config_path,
                        scenario_override=selected_scenario,
                        runtime_config_dir=tmp_path / "inference_runtime",
                        write_snapshots=False,
                    )

                    for bundle in (training_bundle, inference_bundle):
                        effective_model = load_yaml(bundle.effective_model_config_path)
                        effective_data = load_yaml(bundle.effective_data_config_path)
                        model_section = effective_model["model"]
                        data_output = effective_data["dataset"]["output"]

                        self.assertEqual(bundle.scenario, selected_scenario)
                        self.assertEqual(model_section["scenario"], selected_scenario)
                        self.assertEqual(
                            model_section["output_fields"], contract["fields"]
                        )
                        self.assertEqual(
                            model_section["generated_channels"],
                            contract["generated_channels"],
                        )
                        self.assertEqual(
                            model_section["condition_eo_channels"],
                            1,
                        )
                        self.assertEqual(
                            model_section["condition_channels"],
                            contract["condition_channels"],
                        )
                        self.assertEqual(data_output["fields"], contract["fields"])
                        self.assertEqual(
                            data_output["include_salinity"],
                            contract["include_salinity"],
                        )
                        self.assertEqual(
                            effective_data["dataset"]["sampling"]["eo_source"],
                            contract["eo_source"],
                        )
                        self.assertEqual(
                            effective_data["dataset"]["sampling"]["eo_var_name"],
                            contract["eo_var_name"],
                        )
                        self.assertEqual(
                            effective_data["dataset"]["surface_conditioning"][
                                "sources"
                            ],
                            ["sss"] if selected_scenario == "salinity" else ["sst"],
                        )

    def test_cnn_baseline_derives_profile_vector_condition_channels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            config = _minimal_super_config(tmp_path, scenario="temperature")
            config["model"]["model_type"] = "cnn_baseline"
            config["model"]["depth_channels"] = 4
            config["model"]["cnn_baseline"] = {
                "include_valid_mask": True,
                "include_eo": None,
                "include_land_mask": None,
            }
            config_path = tmp_path / "super.yaml"
            _write_yaml(config_path, config)

            bundle = load_pixel_training_config(
                config_path_value=config_path,
                runtime_config_dir=tmp_path / "runtime",
                write_snapshots=False,
            )

        self.assertEqual(bundle.model_cfg["model"]["generated_channels"], 4)
        self.assertEqual(bundle.model_cfg["model"]["condition_mask_channels"], 4)
        self.assertEqual(bundle.model_cfg["model"]["condition_channels"], 10)

    def test_unet2d_baseline_derives_flattened_condition_channels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            config = _minimal_super_config(tmp_path, scenario="temperature")
            config["model"]["model_type"] = "unet2d_baseline"
            config["model"]["depth_channels"] = 4
            config["model"]["unet_baseline"] = {"per_channel_valid_mask": True}
            config_path = tmp_path / "super.yaml"
            _write_yaml(config_path, config)

            bundle = load_pixel_training_config(
                config_path_value=config_path,
                runtime_config_dir=tmp_path / "runtime",
                write_snapshots=False,
            )

        self.assertEqual(bundle.model_cfg["model"]["generated_channels"], 4)
        self.assertEqual(bundle.model_cfg["model"]["condition_mask_channels"], 4)
        self.assertEqual(bundle.model_cfg["model"]["condition_channels"], 10)

    def test_depth_aware_diffusion_contract_derives_mask_and_wet_channels(self) -> None:
        """Depth-aware diffusion channels are derived for every pixel scenario."""
        for scenario in ("temperature", "salinity", "joint"):
            with (
                self.subTest(scenario=scenario),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                tmp_path = Path(tmpdir)
                config = _minimal_super_config(tmp_path, scenario=scenario)
                config["model"]["depth_channels"] = 4
                config["model"]["condition_per_depth_valid_mask"] = True
                config["model"]["condition_use_wet_mask"] = True
                config["model"]["mask_diffusion_with_wet_mask"] = True
                config["data"]["dataset"]["wet_domain"] = {"enabled": True}
                config_path = tmp_path / "super.yaml"
                _write_yaml(config_path, config)

                bundle = load_pixel_training_config(
                    config_path_value=config_path,
                    runtime_config_dir=tmp_path / "runtime",
                    write_snapshots=False,
                )

                generated = 4 * len(bundle.model_cfg["model"]["output_fields"])
                # Generated + EO + per-depth valid + land + wet-domain channels.
                self.assertEqual(
                    bundle.model_cfg["model"]["condition_mask_channels"], generated
                )
                self.assertEqual(
                    bundle.model_cfg["model"]["condition_channels"],
                    generated * 3 + 2,
                )

    def test_diffusion_contract_validates_climatology_and_baseline_isolated(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            config = _minimal_super_config(tmp_path)
            config["model"]["climatology_residual"] = True
            config_path = tmp_path / "invalid.yaml"
            _write_yaml(config_path, config)
            with self.assertRaisesRegex(ValueError, "climatology_residual"):
                load_pixel_training_config(
                    config_path_value=config_path,
                    runtime_config_dir=tmp_path / "runtime-invalid",
                    write_snapshots=False,
                )

            baseline = _minimal_super_config(tmp_path)
            baseline["model"]["model_type"] = "unet2d_baseline"
            baseline["model"]["depth_channels"] = 4
            baseline["model"]["condition_use_wet_mask"] = True
            baseline["model"]["mask_diffusion_with_wet_mask"] = True
            baseline["model"]["unet_baseline"] = {"per_channel_valid_mask": True}
            baseline_path = tmp_path / "baseline.yaml"
            _write_yaml(baseline_path, baseline)
            bundle = load_pixel_training_config(
                config_path_value=baseline_path,
                runtime_config_dir=tmp_path / "runtime-baseline",
                write_snapshots=False,
            )
            self.assertEqual(bundle.model_cfg["model"]["condition_channels"], 10)

            for model_type in ("idw_baseline", "lstm_baseline"):
                with self.subTest(model_type=model_type):
                    legacy_baseline = _minimal_super_config(tmp_path)
                    legacy_baseline["model"]["model_type"] = model_type
                    legacy_baseline["model"]["condition_use_wet_mask"] = True
                    legacy_baseline["model"]["mask_diffusion_with_wet_mask"] = True
                    legacy_path = tmp_path / f"{model_type}.yaml"
                    _write_yaml(legacy_path, legacy_baseline)
                    load_pixel_training_config(
                        config_path_value=legacy_path,
                        runtime_config_dir=tmp_path / f"runtime-{model_type}",
                        write_snapshots=False,
                    )

    def test_invalid_scenario_and_override_fail_clearly(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported pixel scenario"):
            resolve_pixel_scenario({"scenario": "oxygen"})

        with self.assertRaisesRegex(KeyError, "does_not_exist"):
            apply_config_overrides(
                ["model.does_not_exist=true"],
                {"model": {"known": False}, "data": {}, "training": {}},
            )

    def test_materialized_effective_configs_instantiate_geotiff_dataset_and_model(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            geotiff_root, _cache_root, land_mask = _make_geotiff_dataset(tmp_path)
            config = _minimal_super_config(tmp_path, scenario="temperature")
            config["data"]["dataset"]["core"]["geotiff_root_dir"] = str(geotiff_root)
            config["data"]["dataset"]["grid"]["land_mask_path"] = str(land_mask)
            config["model"]["depth_channels"] = 2
            config["model"]["condition_include_eo"] = False
            config["model"]["condition_use_land_mask"] = False
            config_path = tmp_path / "super.yaml"
            _write_yaml(config_path, config)

            bundle = load_pixel_training_config(
                config_path_value=config_path,
                runtime_config_dir=tmp_path / "runtime",
                snapshot_dir=tmp_path / "snapshots",
            )
            dataset = build_dataset(
                bundle.effective_data_config_path,
                bundle.data_cfg["dataset"],
                split="train",
            )
            model = PixelDiffusionConditional.from_config(
                bundle.effective_model_config_path,
                bundle.effective_data_config_path,
                bundle.effective_training_config_path,
            )

            self.assertGreater(len(dataset), 0)
            self.assertEqual(model.output_fields, ("temperature",))
            self.assertEqual(model.model.generated_channels, 2)
            self.assertEqual(model.model.condition_channels, 3)
            self.assertTrue((tmp_path / "snapshots" / "super.yaml").is_file())
            self.assertTrue(
                (tmp_path / "snapshots" / "data_config_effective.yaml").is_file()
            )

    def test_inference_super_config_derives_all_scenarios(self) -> None:
        expected = {
            "temperature": (["temperature"], 50, 53, False, "ostia", "analysed_sst"),
            "salinity": (["salinity"], 50, 53, True, "sss", "sos"),
            "joint": (
                ["temperature", "salinity"],
                100,
                103,
                True,
                "ostia",
                "analysed_sst",
            ),
        }
        for scenario, (
            fields,
            generated,
            condition,
            include_salinity,
            eo_source,
            eo_var_name,
        ) in expected.items():
            with self.subTest(scenario=scenario):
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_path = Path(tmpdir)
                    config_path = tmp_path / "inference_super.yaml"
                    _write_yaml(
                        config_path,
                        _minimal_super_config(tmp_path, scenario=scenario),
                    )

                    bundle = load_pixel_inference_config(
                        config_path_value=config_path,
                        runtime_config_dir=tmp_path / "runtime",
                        write_snapshots=False,
                    )

                    self.assertEqual(bundle.scenario, scenario)
                    self.assertEqual(bundle.model_cfg["model"]["output_fields"], fields)
                    self.assertEqual(
                        bundle.model_cfg["model"]["generated_channels"], generated
                    )
                    self.assertEqual(
                        bundle.model_cfg["model"]["condition_channels"], condition
                    )
                    self.assertEqual(
                        bundle.data_cfg["dataset"]["output"]["include_salinity"],
                        include_salinity,
                    )
                    self.assertEqual(
                        bundle.data_cfg["dataset"]["sampling"]["eo_source"],
                        eo_source,
                    )
                    self.assertEqual(
                        bundle.data_cfg["dataset"]["sampling"]["eo_var_name"],
                        eo_var_name,
                    )

    def test_inference_super_config_materializes_and_propagates_settings(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            geotiff_root, _cache_root, land_mask = _make_geotiff_dataset(tmp_path)
            config = _minimal_super_config(tmp_path, scenario="salinity")
            config["data"]["dataset"]["core"]["geotiff_root_dir"] = str(geotiff_root)
            config["data"]["dataset"]["grid"]["land_mask_path"] = str(land_mask)
            config["data"]["dataloader"]["val_shuffle"] = True
            config["model"]["depth_channels"] = 2
            config["model"]["condition_include_eo"] = False
            config["model"]["condition_use_valid_mask"] = True
            config["model"]["condition_mask_channels"] = 2
            config["model"]["condition_use_land_mask"] = True
            config["model"]["unet"]["dim"] = 12
            config["training"]["dataloader"]["batch_size"] = 3
            config["training"]["training"]["validation_sampling"][
                "ddim_num_timesteps"
            ] = 1
            config["inference"]["grid"]["patch_stride"] = 4
            config["inference"]["grid"]["min_ocean_fraction"] = 0.25
            config["inference"]["dataloader"]["batch_size"] = 5
            config_path = tmp_path / "inference_super.yaml"
            _write_yaml(config_path, config)

            bundle = load_pixel_inference_config(
                config_path_value=config_path,
                overrides=[
                    "inference.dataloader.num_workers=0",
                    "model.condition_mask_channels=3",
                    "model.condition_channels=5",
                ],
                runtime_config_dir=tmp_path / "runtime",
                snapshot_dir=tmp_path / "snapshots",
            )
            effective_model = load_yaml(bundle.effective_model_config_path)
            effective_data = load_yaml(bundle.effective_data_config_path)
            effective_training = load_yaml(bundle.effective_training_config_path)
            effective_inference = load_yaml(bundle.effective_inference_config_path)
            dataset = build_dataset(
                bundle.effective_data_config_path,
                bundle.data_cfg["dataset"],
                split="train",
            )
            model = PixelDiffusionConditional.from_config(
                bundle.effective_model_config_path,
                bundle.effective_data_config_path,
                bundle.effective_training_config_path,
            )

            self.assertGreater(len(dataset), 0)
            self.assertEqual(dataset.eo_source, "sss")
            self.assertEqual(dataset.eo_var_name, "sos")
            self.assertTrue(effective_data["dataloader"]["val_shuffle"])
            self.assertEqual(effective_model["model"]["output_fields"], ["salinity"])
            self.assertEqual(effective_model["model"]["generated_channels"], 2)
            self.assertEqual(effective_model["model"]["condition_channels"], 5)
            self.assertEqual(effective_model["model"]["condition_mask_channels"], 3)
            self.assertEqual(
                effective_data["dataset"]["output"]["fields"], ["salinity"]
            )
            self.assertTrue(effective_data["dataset"]["output"]["include_salinity"])
            self.assertEqual(effective_training["dataloader"]["batch_size"], 3)
            self.assertEqual(
                effective_inference["inference"]["grid"]["patch_stride"], 4
            )
            self.assertEqual(
                effective_inference["inference"]["grid"]["min_ocean_fraction"],
                0.25,
            )
            self.assertEqual(
                effective_inference["inference"]["dataloader"]["batch_size"], 5
            )
            self.assertEqual(
                effective_inference["inference"]["dataloader"]["num_workers"], 0
            )
            self.assertEqual(model.output_fields, ("salinity",))
            self.assertEqual(model.model.generated_channels, 2)
            self.assertEqual(model.model.condition_channels, 5)
            self.assertTrue((tmp_path / "snapshots" / "inference_super.yaml").is_file())
            self.assertTrue(
                (tmp_path / "snapshots" / "inference_config_effective.yaml").is_file()
            )


if __name__ == "__main__":
    unittest.main()
