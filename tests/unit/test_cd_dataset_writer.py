"""Tests for scenesmith.change_detection.dataset_writer (SceneSmith-CD meta persistence)."""

from pathlib import Path

import pytest
import yaml

from scenesmith.change_detection.config import CDConfig
from scenesmith.change_detection.coverage_planner import CoveragePlan
from scenesmith.change_detection.dataset_writer import build_scene_meta
from scenesmith.change_detection.navmesh import build_navmesh
from scenesmith.change_detection.sample_scene_states import sample_states, write_state
from scenesmith.change_detection.scene_inventory import load_scene_inventory
from scenesmith.change_detection.trajectories import Trajectory
from scenesmith.change_detection.view_matching import ViewMatchCache

SCENE_047_DIR = Path(__file__).resolve().parents[2] / "data" / "House" / "scene_047"

pytestmark = pytest.mark.skipif(
    not SCENE_047_DIR.exists(),
    reason="Example scenes not found under data/House (see README)",
)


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
def meta_dir(inventory, navmesh, states, cfg, tmp_path_factory):
    data_root = tmp_path_factory.mktemp("cd_meta")
    states_dir = data_root / "scenes-cd" / inventory.scene_id
    for s in states:
        write_state(SCENE_047_DIR, inventory, s, states_dir)
    return build_scene_meta(SCENE_047_DIR, states_dir, data_root, cfg, navmesh, inventory, states)


def test_meta_dir_has_manifest_with_extended_schema(meta_dir, inventory, states):
    import json

    manifest = json.loads((meta_dir / "manifest.json").read_text())
    assert manifest["scene_id"] == inventory.scene_id
    assert manifest["num_objects_total"] == len(inventory.objects)
    assert manifest["source_scene_path"] is not None
    assert len(manifest["states"]) == len(states)
    for entry, state in zip(manifest["states"], states):
        assert entry["name"] == f"state_{state.state_index:02d}"
        assert entry["handle"] == f"{inventory.scene_id}__state_{state.state_index:02d}"
        assert entry["num_objects_kept"] == len(state.kept_ids)


def test_meta_dir_has_flat_state_objects_meta(meta_dir, states):
    import json

    for state in states:
        path = meta_dir / f"state_{state.state_index:02d}.objects_meta.json"
        assert path.exists()
        entries = json.loads(path.read_text())
        assert {e["stable_id"] for e in entries} == state.kept_ids


def test_coverage_plans_and_trajectories_round_trip(meta_dir, states):
    for state in states:
        plan_path = meta_dir / f"coverage_plan_default_{state.state_index:02d}.json"
        assert plan_path.exists()
        plan = CoveragePlan.load(plan_path)
        assert plan.state_index == state.state_index
        assert plan.num_targets == len(state.kept_ids)

        traj_path = meta_dir / f"default_trajectory_{state.state_index:02d}.json"
        assert traj_path.exists()
        trajectory = Trajectory.load(traj_path)
        assert len(trajectory.frames) > 0


def test_config_yaml_round_trips(meta_dir, cfg):
    loaded = yaml.safe_load((meta_dir / "config.yaml").read_text())
    assert loaded["camera"]["eye_height_m"] == cfg.camera.eye_height_m
    assert loaded["sampling"]["seed"] == cfg.sampling.seed
    assert loaded["view_match"]["k"] == cfg.view_match.k


def test_view_match_caches_cover_every_state_pair(meta_dir, states):
    n = len(states)
    expected_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    assert len(expected_pairs) == 3  # C(3, 2) for the default 3-state config.

    for i, j in expected_pairs:
        path = meta_dir / f"view_match_default_{i:02d}{j:02d}.npz"
        assert path.exists()
        cache = ViewMatchCache.load(path)
        assert cache.traj_i == i
        assert cache.traj_j == j


def test_warm_rerun_skips_renderer_build_when_plans_already_persisted(
    inventory, navmesh, states, cfg, tmp_path_factory, monkeypatch
):
    """A second build_scene_meta call must load saved plans and trajectories instead of building a
    renderer again.
    """
    import scenesmith.change_detection.dataset_writer as dataset_writer_module

    data_root = tmp_path_factory.mktemp("cd_meta_warm_rerun")
    states_dir = data_root / "scenes-cd" / inventory.scene_id
    for s in states:
        write_state(SCENE_047_DIR, inventory, s, states_dir)

    # Cold build: populates coverage_plan_*.json / *_trajectory_*.json for every state.
    build_scene_meta(SCENE_047_DIR, states_dir, data_root, cfg, navmesh, inventory, states)

    call_count = 0
    real_build = dataset_writer_module.build_trajectory_renderer

    def _counting_build(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return real_build(*args, **kwargs)

    monkeypatch.setattr(dataset_writer_module, "build_trajectory_renderer", _counting_build)

    # Warm rerun: every state's plan/trajectory already exists, so this must not call
    # build_trajectory_renderer at all.
    build_scene_meta(SCENE_047_DIR, states_dir, data_root, cfg, navmesh, inventory, states)

    assert call_count == 0


def test_view_match_only_rebuilds_caches_without_renderer_or_sidecar_writes(
    inventory, navmesh, states, cfg, tmp_path_factory, monkeypatch
):
    """`view_match_only=True` must rebuild every view-match cache from persisted trajectories
    while never calling build_trajectory_renderer and never touching manifest.json/config.yaml
    (the state/provenance files) -- see build_scene_meta's docstring."""
    import scenesmith.change_detection.dataset_writer as dataset_writer_module

    data_root = tmp_path_factory.mktemp("cd_meta_view_match_only")
    states_dir = data_root / "scenes-cd" / inventory.scene_id
    for s in states:
        write_state(SCENE_047_DIR, inventory, s, states_dir)

    meta_dir = build_scene_meta(SCENE_047_DIR, states_dir, data_root, cfg, navmesh, inventory, states)

    manifest_path = meta_dir / "manifest.json"
    config_path = meta_dir / "config.yaml"
    manifest_mtime = manifest_path.stat().st_mtime_ns
    config_mtime = config_path.stat().st_mtime_ns

    view_match_paths = sorted(meta_dir.glob("view_match_default_*.npz"))
    assert view_match_paths
    view_match_mtimes_before = {p: p.stat().st_mtime_ns for p in view_match_paths}

    call_count = 0
    real_build = dataset_writer_module.build_trajectory_renderer

    def _counting_build(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return real_build(*args, **kwargs)

    monkeypatch.setattr(dataset_writer_module, "build_trajectory_renderer", _counting_build)

    build_scene_meta(
        SCENE_047_DIR, states_dir, data_root, cfg, navmesh, inventory, states, view_match_only=True
    )

    assert call_count == 0
    assert manifest_path.stat().st_mtime_ns == manifest_mtime
    assert config_path.stat().st_mtime_ns == config_mtime
    for p in view_match_paths:
        assert p.stat().st_mtime_ns > view_match_mtimes_before[p]


def test_force_rebuild_also_refreshes_view_match_caches(
    inventory, navmesh, states, cfg, tmp_path_factory
):
    """A rebuilt trajectory must invalidate every view-match cache that includes it -- a
    force_rebuild rerun should not leave view_match_*.npz files derived from the stale
    trajectories in place."""
    data_root = tmp_path_factory.mktemp("cd_meta_force_rebuild_view_match")
    states_dir = data_root / "scenes-cd" / inventory.scene_id
    for s in states:
        write_state(SCENE_047_DIR, inventory, s, states_dir)

    meta_dir = build_scene_meta(SCENE_047_DIR, states_dir, data_root, cfg, navmesh, inventory, states)
    view_match_paths = sorted(meta_dir.glob("view_match_default_*.npz"))
    assert view_match_paths
    view_match_mtimes_before = {p: p.stat().st_mtime_ns for p in view_match_paths}

    build_scene_meta(
        SCENE_047_DIR, states_dir, data_root, cfg, navmesh, inventory, states, force_rebuild=True
    )

    for p in view_match_paths:
        assert p.stat().st_mtime_ns > view_match_mtimes_before[p]
