"""Tests for scenesmith.change_detection.config."""

import pytest

from scenesmith.change_detection.config import CDConfig


def test_default_config_matches_reference_values():
    """Values ported from the HSSD-CD reference default yaml should match exactly."""
    cfg = CDConfig.load()

    assert cfg.camera.eye_height_m == 1.5
    assert cfg.camera.hfov_degrees == 90.0
    assert cfg.camera.planning_resolution == (256, 256)
    assert cfg.camera.render_resolution == (512, 512)

    assert cfg.sampling.num_states == 3
    assert cfg.sampling.keep_ratio == 0.75
    assert cfg.sampling.min_pairwise_diff == 0.15

    assert cfg.coverage_plan.spacing_m == 1.5
    assert cfg.coverage_plan.yaw_count == 8
    assert cfg.coverage_plan.pitch_degrees == (-20.0, 0.0, 20.0)
    assert cfg.coverage_plan.min_pixels == 200
    assert cfg.coverage_plan.target_fraction == 0.90

    assert cfg.trajectory.walk_step_m == 0.15
    assert cfg.trajectory.rotation_step_deg == 10.0
    assert cfg.trajectory.dwell_frames == 2
    assert cfg.trajectory.fps == 30.0


def test_partial_override_only_changes_specified_keys(tmp_path):
    """A partial override YAML should only touch the keys it names."""
    override_path = tmp_path / "override.yaml"
    override_path.write_text("sampling:\n  keep_ratio: 0.5\n  seed: 7\n")

    cfg = CDConfig.load(override_path)

    assert cfg.sampling.keep_ratio == 0.5
    assert cfg.sampling.seed == 7
    # Untouched sibling key keeps its default.
    assert cfg.sampling.min_pairwise_diff == 0.15
    # Untouched sections keep their defaults entirely.
    assert cfg.camera.eye_height_m == 1.5


def test_unknown_top_level_key_raises(tmp_path):
    override_path = tmp_path / "bad.yaml"
    override_path.write_text("bogus_section:\n  x: 1\n")

    with pytest.raises(ValueError, match="Unknown config key"):
        CDConfig.load(override_path)


def test_unknown_nested_key_raises(tmp_path):
    override_path = tmp_path / "bad.yaml"
    override_path.write_text("sampling:\n  bogus_key: 1\n")

    with pytest.raises(ValueError, match="Unknown config key"):
        CDConfig.load(override_path)
