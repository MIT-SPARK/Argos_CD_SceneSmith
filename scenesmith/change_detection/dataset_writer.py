"""Per-scene metadata in `scenes-cd-meta/<scene_id>/`: manifest, coverage plans, trajectories,
config and view-match caches, so plans can be reloaded without re-solving them.
"""

from __future__ import annotations

import dataclasses as dc
import logging

from pathlib import Path

import yaml

from scenesmith.change_detection.config import CDConfig
from scenesmith.change_detection.coverage_planner import CoveragePlan, build_coverage_plan
from scenesmith.change_detection.navmesh import HouseNavmesh
from scenesmith.change_detection.sample_scene_states import SceneState, write_manifest
from scenesmith.change_detection.scene_inventory import SceneInventory
from scenesmith.change_detection.trajectories import Trajectory, assemble_trajectory
from scenesmith.change_detection.trajectory_renderer import build_trajectory_renderer
from scenesmith.change_detection.view_matching import build_view_match_caches_for_scene

console_logger = logging.getLogger(__name__)


def build_scene_meta(
    scene_dir: Path,
    states_dir: Path,
    data_root: Path,
    cd_config: CDConfig,
    navmesh: HouseNavmesh,
    inventory: SceneInventory,
    states: list[SceneState],
    plan_name: str = "default",
    force_rebuild: bool = False,
    overwrite_view_match: bool = False,
    view_match_only: bool = False,
) -> Path:
    """Populate `<data_root>/scenes-cd-meta/<scene_id>/` for one scene.

    Args:
        scene_dir: Scene root (with `combined_house/house.dmd.yaml`).
        states_dir: Folder with each state's `state_NN/house.dmd.yaml`.
        data_root: Root of `scenes-cd-meta/`.
        cd_config: Resolved config, saved as `config.yaml`.
        navmesh: The scene's HouseNavmesh.
        inventory: The scene's SceneInventory.
        states: Sampled states.
        plan_name: Name used in plan, trajectory and view-match file names.
        force_rebuild: Recompute plans and trajectories even if saved (otherwise they are loaded,
            which skips the expensive renderer build).
        overwrite_view_match: Rebuild view-match caches; implied when a trajectory was rebuilt.
        view_match_only: Only rebuild view-match caches from saved trajectories.

    Returns:
        The `meta_dir` path.
    """
    meta_dir = data_root / "scenes-cd-meta" / inventory.scene_id
    meta_dir.mkdir(parents=True, exist_ok=True)

    if not view_match_only:
        source_scene_path = scene_dir / "combined_house" / "house.dmd.yaml"
        write_manifest(
            inventory.scene_id,
            states,
            cd_config.sampling,
            meta_dir,
            source_scene_path=source_scene_path,
            num_objects_total=len(inventory.objects),
        )

        for state in states:
            _write_flat_state_meta(meta_dir, state)

    trajectories: dict[int, Trajectory] = {}
    any_trajectory_rebuilt = False
    for state in states:
        coverage_plan_path = _coverage_plan_path(meta_dir, plan_name, state.state_index)
        trajectory_path = _trajectory_path(meta_dir, plan_name, state.state_index)

        if view_match_only:
            # Never solves/rebuilds -- reuse only what's already on disk.
            if trajectory_path.exists():
                trajectories[state.state_index] = Trajectory.load(trajectory_path)
            else:
                console_logger.warning(
                    f"Scene {inventory.scene_id}, state {state.state_index}: no persisted "
                    f"trajectory at {trajectory_path.name} -- skipping (view_match_only=True "
                    "never builds one)."
                )
            continue

        if not force_rebuild and coverage_plan_path.exists() and trajectory_path.exists():
            # Warm rerun: reuse what a prior build_scene_meta call already solved/rendered for
            # this state instead of paying another build_trajectory_renderer call to redo it.
            console_logger.info(
                f"Scene {inventory.scene_id}, state {state.state_index}: coverage plan + "
                f"trajectory already exist at {coverage_plan_path.name}/{trajectory_path.name} -- "
                "skipping rebuild (pass force_rebuild=True to redo)."
            )
            trajectories[state.state_index] = Trajectory.load(trajectory_path)
            continue

        state_dmd_path = states_dir / f"state_{state.state_index:02d}" / "house.dmd.yaml"
        with build_trajectory_renderer(
            state_dmd_path,
            scene_dir,
            width=cd_config.camera.planning_resolution[0],
            height=cd_config.camera.planning_resolution[1],
            hfov_degrees=cd_config.camera.hfov_degrees,
        ) as planning_renderer:
            plan = build_coverage_plan(
                scene_id=inventory.scene_id,
                state_index=state.state_index,
                navmesh=navmesh,
                renderer=planning_renderer,
                target_ids=sorted(state.kept_ids),
                config=cd_config.coverage_plan,
                eye_height_m=cd_config.camera.eye_height_m,
                hfov_degrees=cd_config.camera.hfov_degrees,
                min_clearance_m=cd_config.navmesh.min_clearance_m,
                # Per-state seed, so different states do not start their routes at the same spot.
                seed=cd_config.sampling.seed + state.state_index,
            )
        plan.save(coverage_plan_path)

        trajectory = assemble_trajectory(
            plan,
            cd_config.trajectory,
            cd_config.camera.eye_height_m,
            cd_config.camera.render_resolution,
            cd_config.camera.hfov_degrees,
        )
        trajectory.save(trajectory_path)
        trajectories[state.state_index] = trajectory
        any_trajectory_rebuilt = True

    if not view_match_only:
        (meta_dir / _config_name(plan_name)).write_text(
            yaml.safe_dump(dc.asdict(cd_config), sort_keys=False)
        )

    if view_match_only and len(trajectories) < 2:
        console_logger.warning(
            f"Scene {inventory.scene_id}: fewer than 2 persisted trajectories available -- "
            "no view-match caches to rebuild."
        )

    build_view_match_caches_for_scene(
        inventory.scene_id,
        meta_dir,
        navmesh,
        trajectories,
        plan_name=plan_name,
        k=cd_config.view_match.k,
        max_line_len_px=cd_config.view_match.max_line_len_px,
        combine_alpha=cd_config.view_match.combine_alpha,
        pose_dist_scale_m=cd_config.view_match.pose_dist_scale_m,
        pose_angle_scale_deg=cd_config.view_match.pose_angle_scale_deg,
        overwrite=view_match_only or overwrite_view_match or any_trajectory_rebuilt,
    )

    return meta_dir


def _write_flat_state_meta(meta_dir: Path, state: SceneState) -> None:
    """Write `meta_dir/state_NN.objects_meta.json` (a copy of the state's object list)."""
    import json

    objects_meta = [{"stable_id": stable_id} for stable_id in sorted(state.kept_ids)]
    (meta_dir / f"state_{state.state_index:02d}.objects_meta.json").write_text(
        json.dumps(objects_meta, indent=2)
    )


def _coverage_plan_path(meta_dir: Path, plan_name: str, state_index: int) -> Path:
    # Always indexed by plan name, even for "default".
    return meta_dir / f"coverage_plan_{plan_name}_{state_index:02d}.json"


def _trajectory_path(meta_dir: Path, plan_name: str, state_index: int) -> Path:
    return meta_dir / f"{plan_name}_trajectory_{state_index:02d}.json"


def _config_name(plan_name: str) -> str:
    return f"{plan_name}_config.yaml" if plan_name != "default" else "config.yaml"


def load_coverage_plan(data_root: Path, scene_id: str, state_index: int, plan_name: str = "default") -> CoveragePlan:
    meta_dir = data_root / "scenes-cd-meta" / scene_id
    return CoveragePlan.load(_coverage_plan_path(meta_dir, plan_name, state_index))


def load_trajectory(data_root: Path, scene_id: str, state_index: int, plan_name: str = "default") -> Trajectory:
    meta_dir = data_root / "scenes-cd-meta" / scene_id
    return Trajectory.load(_trajectory_path(meta_dir, plan_name, state_index))
