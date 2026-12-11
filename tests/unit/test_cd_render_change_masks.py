"""Tests for scenesmith.change_detection.render_change_masks (need data/House; skipped otherwise)."""

from pathlib import Path

import numpy as np
import pytest

from scenesmith.change_detection.config import CDConfig
from scenesmith.change_detection.coverage_planner import build_coverage_plan
from scenesmith.change_detection.navmesh import build_navmesh
from scenesmith.change_detection.render_change_masks import render_change_masks_for_pair
from scenesmith.change_detection.sample_scene_states import sample_states, write_state
from scenesmith.change_detection.scene_inventory import load_scene_inventory
from scenesmith.change_detection.trajectories import assemble_trajectory
from scenesmith.change_detection.trajectory_renderer import (
    RESERVED_CHANGE_LABEL,
    RendererCache,
    build_trajectory_renderer,
    look_at,
)

SCENE_047_DIR = Path(__file__).resolve().parents[2] / "data" / "House" / "scene_047"

pytestmark = pytest.mark.skipif(
    not SCENE_047_DIR.exists(),
    reason="Example scenes not found under data/House (see README)",
)

_TEST_RESOLUTION = (64, 64)  # Small for test speed -- this suite only checks structure/counts.


@pytest.fixture(scope="module")
def cfg():
    return CDConfig.load()


@pytest.fixture(scope="module")
def inventory(cfg):
    return load_scene_inventory(SCENE_047_DIR, config=cfg.inventory)


@pytest.fixture(scope="module")
def navmesh(inventory, cfg):
    return build_navmesh(SCENE_047_DIR, inventory, config=cfg.navmesh)


@pytest.fixture(scope="module")
def states(inventory, cfg):
    return sample_states(inventory, cfg.sampling)


@pytest.fixture(scope="module")
def states_dir(inventory, states, tmp_path_factory):
    d = tmp_path_factory.mktemp("cd_mask_states")
    for state in states:
        write_state(SCENE_047_DIR, inventory, state, d)
    return d


def _small_trajectory(inventory, navmesh, states_dir, state, cfg, n_frames=6):
    dmd_path = states_dir / f"state_{state.state_index:02d}" / "house.dmd.yaml"
    renderer = build_trajectory_renderer(
        dmd_path,
        SCENE_047_DIR,
        width=cfg.camera.planning_resolution[0],
        height=cfg.camera.planning_resolution[1],
        hfov_degrees=cfg.camera.hfov_degrees,
    )
    plan = build_coverage_plan(
        scene_id=inventory.scene_id,
        state_index=state.state_index,
        navmesh=navmesh,
        renderer=renderer,
        target_ids=sorted(state.kept_ids),
        config=cfg.coverage_plan,
        eye_height_m=cfg.camera.eye_height_m,
        hfov_degrees=cfg.camera.hfov_degrees,
        min_clearance_m=cfg.navmesh.min_clearance_m,
        seed=cfg.sampling.seed,
    )
    trajectory = assemble_trajectory(
        plan, cfg.trajectory, cfg.camera.eye_height_m, _TEST_RESOLUTION, cfg.camera.hfov_degrees
    )
    trajectory.frames = trajectory.frames[:n_frames]
    return trajectory


@pytest.fixture(scope="module")
def trajectories(inventory, navmesh, states, states_dir, cfg):
    return [_small_trajectory(inventory, navmesh, states_dir, s, cfg) for s in states[:2]]


def test_output_directory_layout_matches_spec(inventory, states, states_dir, trajectories, cfg, tmp_path):
    result = render_change_masks_for_pair(
        scene_id=inventory.scene_id,
        scene_dir=SCENE_047_DIR,
        states_dir=states_dir,
        state_a=states[0],
        state_b=states[1],
        trajectory_a=trajectories[0],
        trajectory_b=trajectories[1],
        render_resolution=_TEST_RESOLUTION,
        output_dir=tmp_path,
        config=cfg.dataset,
    )
    idx_a, idx_b = states[0].state_index, states[1].state_index
    name_a = f"scene{idx_a}"
    name_b = f"scene{idx_b}"
    name_a_to_b = f"scene{idx_a}_to_scene{idx_b}"
    name_b_to_a = f"scene{idx_b}_to_scene{idx_a}"

    assert (tmp_path / f"{name_a}_frames").is_dir()
    assert (tmp_path / f"{name_b}_frames").is_dir()
    assert (tmp_path / f"change_mask_{name_a_to_b}_frames").is_dir()
    assert (tmp_path / f"change_mask_{name_b_to_a}_frames").is_dir()
    assert (tmp_path / f"change_mask_{name_a_to_b}_overlay.mp4").exists()
    assert (tmp_path / f"change_mask_{name_b_to_a}_overlay.mp4").exists()
    assert (tmp_path / "manifest.json").exists()

    n_frames = len(trajectories[0].frames)
    color_frames = sorted((tmp_path / f"{name_a}_frames").glob("*.jpg"))
    mask_frames = sorted((tmp_path / f"change_mask_{name_a_to_b}_frames").glob("*.jpg"))
    assert len(color_frames) == n_frames
    assert len(mask_frames) == n_frames
    assert color_frames[0].name == f"{name_a}_0000.jpg"
    assert mask_frames[0].name == f"change_mask_{name_a_to_b}_0000.jpg"

    assert result["num_kept_a"] == len(states[0].kept_ids)
    assert result["num_kept_b"] == len(states[1].kept_ids)
    assert result["change_semantic_id"] == RESERVED_CHANGE_LABEL


def test_manifest_json_has_pair_entry(inventory, states, states_dir, trajectories, cfg, tmp_path):
    import json

    render_change_masks_for_pair(
        scene_id=inventory.scene_id,
        scene_dir=SCENE_047_DIR,
        states_dir=states_dir,
        state_a=states[0],
        state_b=states[1],
        trajectory_a=trajectories[0],
        trajectory_b=trajectories[1],
        render_resolution=_TEST_RESOLUTION,
        output_dir=tmp_path,
        config=cfg.dataset,
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    idx_a, idx_b = states[0].state_index, states[1].state_index
    key = f"{idx_a}_vs_{idx_b}"
    assert key in manifest["pairs"]
    assert manifest["pairs"][key]["scene_handle_a"] == f"{inventory.scene_id}__state_{idx_a:02d}"


def test_mask_is_zero_when_changed_object_never_in_frame(states_dir):
    """Synthetic case: a trajectory that never looks toward the removed object should produce an
    all-zero mask for every frame."""
    dmd_path = states_dir / "state_00" / "house.dmd.yaml"
    # Pick an object that's kept in state 0 (so it's a real geometry in this dmd) purely to
    # exercise the "changed but never in frame" path deterministically.
    renderer = build_trajectory_renderer(
        dmd_path,
        SCENE_047_DIR,
        width=64,
        height=64,
        changed_stable_ids={"walk_in_closet_wardrobe_0"},
    )
    # A pose looking at the hallway, far from the walk-in closet.
    pose = look_at([1.8, 8.0, 1.5], [1.8, 6.9, 1.5])
    frames = renderer.render(pose)
    mask = frames.label == RESERVED_CHANGE_LABEL
    assert not mask.any()


def test_mask_is_nonzero_when_changed_object_is_in_frame():
    """Synthetic case: a trajectory that does look at a marked-changed object should produce a
    nonzero mask on at least one frame -- the actual acceptance test from the plan (does the
    mask track a real removal, not just structural correctness)."""
    dmd_path = SCENE_047_DIR / "combined_house" / "house.dmd.yaml"
    renderer = build_trajectory_renderer(
        dmd_path, SCENE_047_DIR, width=128, height=128, changed_stable_ids={"bedroom_bed_0"}
    )
    pose = look_at([1.0, 3.0, 1.5], [2.8, 6.2, 1.5])
    frames = renderer.render(pose)
    mask = frames.label == RESERVED_CHANGE_LABEL
    assert mask.sum() > 0


def test_shared_renderer_cache_builds_a_state_once_across_two_pairs(
    inventory, navmesh, states, states_dir, cfg, tmp_path, monkeypatch
):
    """With a shared RendererCache, state 0 (in pairs (0,1) and (0,2)) must be built only once."""
    import scenesmith.change_detection.render_change_masks as render_change_masks_module

    build_count_by_state = {}
    real_build = render_change_masks_module.build_trajectory_renderer

    def _counting_build(state_dmd_path, *args, **kwargs):
        build_count_by_state[str(state_dmd_path)] = build_count_by_state.get(str(state_dmd_path), 0) + 1
        return real_build(state_dmd_path, *args, **kwargs)

    monkeypatch.setattr(render_change_masks_module, "build_trajectory_renderer", _counting_build)

    trajectory_0 = _small_trajectory(inventory, navmesh, states_dir, states[0], cfg, n_frames=3)
    trajectory_1 = _small_trajectory(inventory, navmesh, states_dir, states[1], cfg, n_frames=3)
    trajectory_2 = _small_trajectory(inventory, navmesh, states_dir, states[2], cfg, n_frames=3)

    cache = RendererCache()
    dmd_0 = states_dir / "state_00" / "house.dmd.yaml"
    dmd_1 = states_dir / "state_01" / "house.dmd.yaml"
    dmd_2 = states_dir / "state_02" / "house.dmd.yaml"
    # One reservation per state: each state's renderer is built at most once per scene.
    cache.reserve((str(dmd_0), _TEST_RESOLUTION), count=1)
    cache.reserve((str(dmd_1), _TEST_RESOLUTION), count=1)
    cache.reserve((str(dmd_2), _TEST_RESOLUTION), count=1)

    # Shared output_dir and state_render_cache: state 0's RGB is written once.
    output_dir = tmp_path / "scene"
    state_render_cache: dict = {}

    try:
        render_change_masks_for_pair(
            scene_id=inventory.scene_id, scene_dir=SCENE_047_DIR, states_dir=states_dir,
            state_a=states[0], state_b=states[1], trajectory_a=trajectory_0, trajectory_b=trajectory_1,
            render_resolution=_TEST_RESOLUTION, output_dir=output_dir, config=cfg.dataset,
            renderer_cache=cache, state_render_cache=state_render_cache,
        )
        render_change_masks_for_pair(
            scene_id=inventory.scene_id, scene_dir=SCENE_047_DIR, states_dir=states_dir,
            state_a=states[0], state_b=states[2], trajectory_a=trajectory_0, trajectory_b=trajectory_2,
            render_resolution=_TEST_RESOLUTION, output_dir=output_dir, config=cfg.dataset,
            renderer_cache=cache, state_render_cache=state_render_cache,
        )
    finally:
        cache.close_all()

    assert build_count_by_state[str(dmd_0)] == 1, "state 0 (used by both pairs) must be built only once"
    assert build_count_by_state[str(dmd_1)] == 1
    assert build_count_by_state[str(dmd_2)] == 1
