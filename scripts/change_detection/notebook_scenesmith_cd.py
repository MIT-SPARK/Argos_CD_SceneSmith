"""SceneSmith-CD walkthrough, one `# %%` cell per pipeline stage (jupytext percent format).

Run the cells in order (or `python scripts/change_detection/notebook_scenesmith_cd.py`). All
poses are Z-up. Figures are written to `tmp/scenesmith_cd_debug/<scene_id>/`.
"""

# %%
from __future__ import annotations

import logging
import sys

from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

DATA_ROOT = REPO_ROOT / "data" / "House"
SCENE_ID = "scene_097"
SCENE_DIR = DATA_ROOT / SCENE_ID

OUT_DIR = REPO_ROOT / "tmp" / "scenesmith_cd_debug" / SCENE_ID
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Cells that build a renderer only for a debug figure are skipped above this object count
# (each build costs 10-30+ GB; scene_099 with 148 objects works, scene_197 with 343 did not).
LARGE_SCENE_OBJECT_THRESHOLD = 200

from scenesmith.change_detection.config import CDConfig  # noqa: E402

cfg = CDConfig.load()

# Step 4 (state sampling) tuning params -- same defaults as cfg.sampling, spelled out here so a
# debugging session can tweak one constant and re-run from that cell down without editing yaml.
NUM_STATES = cfg.sampling.num_states
KEEP_RATIO = cfg.sampling.keep_ratio
MIN_PAIRWISE_DIFF = cfg.sampling.min_pairwise_diff
SEED = cfg.sampling.seed
MAX_RESAMPLE_ATTEMPTS = cfg.sampling.max_resample_attempts

# Step 2 (navmesh) tuning params.
ROBOT_WIDTH_M = cfg.navmesh.robot_width_m
METERS_PER_PIXEL = cfg.navmesh.meters_per_pixel
MIN_CLEARANCE_M = cfg.navmesh.min_clearance_m

# Step 3 (renderer) / camera params, shared with coverage planning + trajectory assembly.
EYE_HEIGHT_M = cfg.camera.eye_height_m
HFOV_DEGREES = cfg.camera.hfov_degrees
PLANNING_RESOLUTION = cfg.camera.planning_resolution
RENDER_RESOLUTION = cfg.camera.render_resolution

# Step 5 (coverage planning) tuning params.
SPACING_M = cfg.coverage_plan.spacing_m
YAW_COUNT = cfg.coverage_plan.yaw_count
PITCH_DEGREES = cfg.coverage_plan.pitch_degrees
MIN_PIXELS = cfg.coverage_plan.min_pixels
TARGET_FRACTION = cfg.coverage_plan.target_fraction
MAX_EXTRA = cfg.coverage_plan.max_extra
USE_ORTOOLS_SET_COVER = cfg.coverage_plan.use_ortools_set_cover
USE_ORTOOLS_ROUTING = cfg.coverage_plan.use_ortools_routing

# Step 6 (trajectory assembly) tuning params.
WALK_STEP_M = cfg.trajectory.walk_step_m
ROTATION_STEP_DEGREES = cfg.trajectory.rotation_step_deg
DWELL_FRAMES = cfg.trajectory.dwell_frames
FPS = cfg.trajectory.fps
FACE_FORWARD_BEFORE_MOVE = cfg.trajectory.face_forward_before_move

# Step 7 (change-mask rendering) params.
PAIR_STATE_INDICES = (0, 1)  # default: state 0 vs state 1

print(f"SceneSmith-CD debug notebook -- scene={SCENE_ID}, out_dir={OUT_DIR}")
print(f"Config: {cfg}")

# %%
# ---------------------------------------------------------------------------
# Step 1: scene inventory (house.dmd.yaml -> objects + support DAG, see scene_inventory.py).
# ---------------------------------------------------------------------------
from scenesmith.change_detection.scene_inventory import (  # noqa: E402
    dump_support_tree,
    load_scene_inventory,
)

inventory = load_scene_inventory(SCENE_DIR, config=cfg.inventory)
by_category: dict[str, int] = {}
for obj in inventory.objects.values():
    by_category[obj.category] = by_category.get(obj.category, 0) + 1

print(f"Step 1: {len(inventory.objects)} objects, {len(inventory.roots())} DAG roots")
print(f"Step 1: by category: {by_category}")

support_tree_path = OUT_DIR / f"{SCENE_ID}_support_tree.txt"
support_tree_path.write_text(dump_support_tree(inventory))
print(f"Step 1: wrote support tree -> {support_tree_path}")

SKIP_DEBUG_RENDERS_FOR_LARGE_SCENES = len(inventory.objects) > LARGE_SCENE_OBJECT_THRESHOLD
if SKIP_DEBUG_RENDERS_FOR_LARGE_SCENES:
    print(
        f"Step 1: {len(inventory.objects)} objects > {LARGE_SCENE_OBJECT_THRESHOLD} -- "
        "skipping debug-only renders below (raw-house sanity triplet, per-state top-down "
        "comparison) for this run."
    )
# SKIP_DEBUG_RENDERS_FOR_LARGE_SCENES = True

# %%
# ---------------------------------------------------------------------------
# Step 2: house navmesh; doorways come from gaps in the wall collision boxes (navmesh.py).
# ---------------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scenesmith.change_detection.navmesh import build_navmesh  # noqa: E402

navmesh = build_navmesh(SCENE_DIR, inventory, config=cfg.navmesh)
print(f"Step 2: {len(navmesh.doorways)} doorways, {len(navmesh.components())} connected component(s)")
for _doorway in navmesh.doorways:
    print(f"  doorway: {_doorway.room_a} <-> {_doorway.room_b} @ {_doorway.world_center}")

rng = np.random.default_rng(SEED)
_a = navmesh.random_point(rng)
_b = navmesh.random_point(rng)
_path = np.array(navmesh.shortest_path(_a, _b))

_fig, _ax = plt.subplots(figsize=(6, 10))
_ax.imshow(
    navmesh.grid,
    origin="lower",
    extent=[
        navmesh.origin[0],
        navmesh.origin[0] + navmesh.grid.shape[1] * navmesh.meters_per_pixel,
        navmesh.origin[1],
        navmesh.origin[1] + navmesh.grid.shape[0] * navmesh.meters_per_pixel,
    ],
    cmap="gray",
)
_ax.plot(_path[:, 0], _path[:, 1], "r-", linewidth=2)
_ax.set_title(f"{SCENE_ID} navmesh (white=walkable) + sample shortest path")
_ax.set_aspect("equal")
navmesh_path = OUT_DIR / f"{SCENE_ID}_navmesh.png"
_fig.savefig(navmesh_path, dpi=120)
plt.close(_fig)
print(f"Step 2: wrote navmesh PNG -> {navmesh_path}")

# %%
# ---------------------------------------------------------------------------
# Step 3: trajectory renderer (Drake RenderEngineVtk, see trajectory_renderer.py).
# ---------------------------------------------------------------------------
from scenesmith.change_detection.trajectory_renderer import (  # noqa: E402
    build_trajectory_renderer,
    look_at,
    time_render_calls,
)

house_dmd_path = SCENE_DIR / "combined_house" / "house.dmd.yaml"
# Debug only: renders the unmodified scene (skipped for large scenes).
if not SKIP_DEBUG_RENDERS_FOR_LARGE_SCENES:
    # Close now: a built diagram holds all decoded textures of the scene.
    with build_trajectory_renderer(
        house_dmd_path,
        SCENE_DIR,
        width=RENDER_RESOLUTION[0],
        height=RENDER_RESOLUTION[1],
        hfov_degrees=HFOV_DEGREES,
    ) as renderer:
        print(f"Step 3: label map covers {len(renderer.label_map)} labeled geometries")

        _sample_pose = look_at([1.8, 8.0, EYE_HEIGHT_M], [1.8, 6.9, EYE_HEIGHT_M])
        _frames = renderer.render(_sample_pose)

        _finite_depth = _frames.depth[np.isfinite(_frames.depth)]
        _depth_norm = _frames.depth.copy()
        _depth_norm[~np.isfinite(_depth_norm)] = _finite_depth.max()
        _depth_norm = (
            (_depth_norm - _finite_depth.min()) / (_finite_depth.max() - _finite_depth.min()) * 255
        ).astype(np.uint8)

        _label_rng = np.random.default_rng(SEED)
        _unique_labels = np.unique(_frames.label)
        _label_rgb = np.zeros((*_frames.label.shape, 3), dtype=np.uint8)
        for _lbl in _unique_labels:
            _label_rgb[_frames.label == _lbl] = _label_rng.integers(0, 255, size=3, dtype=np.uint8)

        _fig, _axes = plt.subplots(1, 3, figsize=(15, 5))
        _axes[0].imshow(_frames.color[:, :, :3])
        _axes[0].set_title("color")
        _axes[1].imshow(_depth_norm, cmap="gray")
        _axes[1].set_title("depth")
        _axes[2].imshow(_label_rgb)
        _axes[2].set_title("label")
        for _ax in _axes:
            _ax.axis("off")
        triplet_path = OUT_DIR / f"{SCENE_ID}_render_triplet.png"
        _fig.savefig(triplet_path, dpi=120)
        plt.close(_fig)
        print(f"Step 3: wrote color/depth/label triplet -> {triplet_path}")

        _timing_poses = [
            look_at([1.8 + 0.01 * i, 8.0 - 0.01 * i, EYE_HEIGHT_M], [1.8, 6.9, EYE_HEIGHT_M])
            for i in range(20)
        ]
        _ms_per_frame = time_render_calls(renderer, _timing_poses)
        print(f"Step 3: {_ms_per_frame:.2f} ms/frame over {len(_timing_poses)} sequential evals")
else:
    print("Step 3: skipped (large-scene debug-render gate) -- see LARGE_SCENE_OBJECT_THRESHOLD.")

# %%
# ---------------------------------------------------------------------------
# Step 4: state sampling (3 states, written as filtered dmd.yaml files).
# ---------------------------------------------------------------------------
from scenesmith.change_detection.sample_scene_states import (  # noqa: E402
    pairwise_jaccard_distances,
    sample_states,
    write_manifest,
    write_state,
)

states = sample_states(inventory, cfg.sampling)
for _state in states:
    print(f"Step 4: state {_state.state_index}: kept={len(_state.kept_ids)} removed={len(_state.removed_ids)}")
print(f"Step 4: pairwise Jaccard distances: {pairwise_jaccard_distances(states)}")

states_dir = OUT_DIR / "states"
for _state in states:
    write_state(SCENE_DIR, inventory, _state, states_dir)
write_manifest(SCENE_ID, states, cfg.sampling, states_dir)
print(f"Step 4: wrote {len(states)} states -> {states_dir}")

# Debug only: top-down render of each state (skipped for large scenes).
if not SKIP_DEBUG_RENDERS_FOR_LARGE_SCENES:
    _house_center = np.array([1.8, 4.55, 0.0])  # scene_047-specific; fine for this fixed-scene notebook.
    _topdown_pose = look_at(
        _house_center + np.array([0.0, 0.0, 12.0]), _house_center, world_up=np.array([0.0, 1.0, 0.0])
    )
    _topdown_images = []
    for _state in states:
        _state_dmd_path = states_dir / f"state_{_state.state_index:02d}" / "house.dmd.yaml"
        # Close each state's renderer before building the next -- only its rendered color array is
        # needed afterward, not the diagram itself (see Step 3 cell's close() note above).
        with build_trajectory_renderer(_state_dmd_path, SCENE_DIR, width=400, height=500) as _state_renderer:
            _topdown_images.append(_state_renderer.render(_topdown_pose).color[:, :, :3])
    _combined_topdown = np.concatenate(_topdown_images, axis=1)
    states_topdown_path = OUT_DIR / f"{SCENE_ID}_states_topdown.png"
    from PIL import Image as _Image  # noqa: E402

    _Image.fromarray(_combined_topdown).save(states_topdown_path)
    print(f"Step 4: wrote states top-down comparison -> {states_topdown_path}")
else:
    print("Step 4: top-down comparison skipped (large-scene debug-render gate).")

# %%
# ---------------------------------------------------------------------------
# Step 5: coverage planning for state 0 (its renderer and targets must match the state).
# ---------------------------------------------------------------------------
from scenesmith.change_detection.coverage_planner import (  # noqa: E402
    build_coverage_plan,
    generate_candidates,
)

plan_state = states[0]
plan_state_dmd_path = states_dir / f"state_{plan_state.state_index:02d}" / "house.dmd.yaml"
plan_renderer = build_trajectory_renderer(
    plan_state_dmd_path,
    SCENE_DIR,
    width=PLANNING_RESOLUTION[0],
    height=PLANNING_RESOLUTION[1],
    hfov_degrees=HFOV_DEGREES,
)
plan_candidates = generate_candidates(
    navmesh, cfg.coverage_plan, EYE_HEIGHT_M, MIN_CLEARANCE_M, seed=SEED
)
plan = build_coverage_plan(
    scene_id=SCENE_ID,
    state_index=plan_state.state_index,
    navmesh=navmesh,
    renderer=plan_renderer,
    target_ids=sorted(plan_state.kept_ids),
    config=cfg.coverage_plan,
    eye_height_m=EYE_HEIGHT_M,
    hfov_degrees=HFOV_DEGREES,
    min_clearance_m=MIN_CLEARANCE_M,
    seed=SEED,
)
print(
    f"Step 5: {len(plan_candidates)} candidates, {plan.num_targets} targets, "
    f"{len(plan.unobservable_ids)} unobservable, {len(plan.route)} route viewpoints, "
    f"{plan.floor_coverage_fraction:.1%} floor coverage"
)
# Close now -- `plan` (the CoveragePlan) is what downstream cells need, not the renderer itself.
plan_renderer.close()

_fig, _ax = plt.subplots(figsize=(6, 10))
_ax.imshow(
    navmesh.grid,
    origin="lower",
    extent=[
        navmesh.origin[0],
        navmesh.origin[0] + navmesh.grid.shape[1] * navmesh.meters_per_pixel,
        navmesh.origin[1],
        navmesh.origin[1] + navmesh.grid.shape[0] * navmesh.meters_per_pixel,
    ],
    cmap="gray",
)
_cand_xy = np.array([c.floor_position for c in plan_candidates])
_ax.scatter(_cand_xy[:, 0], _cand_xy[:, 1], s=8, c="lightblue", alpha=0.4, label="candidates")
_route_xy = np.array([r["position"][:2] for r in plan.route])
_ax.plot(_route_xy[:, 0], _route_xy[:, 1], "r-", linewidth=1.5, alpha=0.7)
_ax.scatter(_route_xy[:, 0], _route_xy[:, 1], s=40, c="red", label="selected route", zorder=5)
_ax.set_title(
    f"{SCENE_ID} state_{plan_state.state_index:02d} coverage route "
    f"({len(plan.route)} viewpoints, {plan.floor_coverage_fraction:.1%} floor coverage)"
)
_ax.legend()
_ax.set_aspect("equal")
coverage_route_path = OUT_DIR / f"{SCENE_ID}_coverage_route.png"
_fig.savefig(coverage_route_path, dpi=120)
plt.close(_fig)
print(f"Step 5: wrote coverage route PNG -> {coverage_route_path}")

# %%
# ---------------------------------------------------------------------------
# Step 6: trajectory assembly (Z-up, see trajectories.py).
# ---------------------------------------------------------------------------
import cv2  # noqa: E402
from pydrake.common.eigen_geometry import Quaternion as _Quaternion  # noqa: E402
from pydrake.math import RigidTransform as _RigidTransform  # noqa: E402
from pydrake.math import RotationMatrix as _RotationMatrix  # noqa: E402

from scenesmith.change_detection.trajectories import assemble_trajectory  # noqa: E402

trajectory = assemble_trajectory(
    plan, cfg.trajectory, EYE_HEIGHT_M, RENDER_RESOLUTION, HFOV_DEGREES
)
print(f"Step 6: {len(trajectory.frames)} frames assembled from a {len(plan.route)}-stop route")

# Sparse preview: render every ~20th frame at full render resolution and assemble an mp4.
render_renderer = build_trajectory_renderer(
    plan_state_dmd_path, SCENE_DIR, width=RENDER_RESOLUTION[0], height=RENDER_RESOLUTION[1], hfov_degrees=HFOV_DEGREES
)
traj_preview_path = OUT_DIR / f"{SCENE_ID}_traj_preview.mp4"
_fourcc = cv2.VideoWriter_fourcc(*"mp4v")
_writer = cv2.VideoWriter(str(traj_preview_path), _fourcc, 5.0, tuple(RENDER_RESOLUTION))
_preview_step = 20
_preview_count = 0
for _i, _frame in enumerate(trajectory.frames):
    if _i % _preview_step != 0:
        continue
    _q = _Quaternion(wxyz=_frame.rotation_wxyz)
    _pose = _RigidTransform(_RotationMatrix(_q), np.array(_frame.position))
    _rendered = render_renderer.render(_pose)
    _writer.write(cv2.cvtColor(_rendered.color[:, :, :3], cv2.COLOR_RGB2BGR))
    _preview_count += 1
_writer.release()
print(f"Step 6: wrote {_preview_count}-frame sparse preview -> {traj_preview_path}")
# Close now; Step 7 builds its own renderers.
render_renderer.close()

# %%
# ---------------------------------------------------------------------------
# Step 7: change masks for state 0 vs state 1, each along its own trajectory.
# ---------------------------------------------------------------------------
from scenesmith.change_detection.render_change_masks import render_change_masks_for_pair  # noqa: E402

pair_a_idx, pair_b_idx = PAIR_STATE_INDICES
pair_state_a = states[pair_a_idx]
pair_state_b = states[pair_b_idx]


def _build_full_trajectory(state):
    _dmd_path = states_dir / f"state_{state.state_index:02d}" / "house.dmd.yaml"
    # Close the planning renderer once the plan exists.
    with build_trajectory_renderer(
        _dmd_path,
        SCENE_DIR,
        width=PLANNING_RESOLUTION[0],
        height=PLANNING_RESOLUTION[1],
        hfov_degrees=HFOV_DEGREES,
    ) as _renderer:
        _plan = build_coverage_plan(
            scene_id=SCENE_ID,
            state_index=state.state_index,
            navmesh=navmesh,
            renderer=_renderer,
            target_ids=sorted(state.kept_ids),
            config=cfg.coverage_plan,
            eye_height_m=EYE_HEIGHT_M,
            hfov_degrees=HFOV_DEGREES,
            min_clearance_m=MIN_CLEARANCE_M,
            seed=SEED,
        )
    return assemble_trajectory(_plan, cfg.trajectory, EYE_HEIGHT_M, RENDER_RESOLUTION, HFOV_DEGREES)


trajectory_a = _build_full_trajectory(pair_state_a) if pair_a_idx != plan_state.state_index else trajectory
trajectory_b = _build_full_trajectory(pair_state_b)

pair_out_dir = OUT_DIR / f"dataset_sample_{pair_a_idx}_vs_{pair_b_idx}"
pair_result = render_change_masks_for_pair(
    scene_id=SCENE_ID,
    scene_dir=SCENE_DIR,
    states_dir=states_dir,
    state_a=pair_state_a,
    state_b=pair_state_b,
    trajectory_a=trajectory_a,
    trajectory_b=trajectory_b,
    render_resolution=RENDER_RESOLUTION,
    output_dir=pair_out_dir,
    config=cfg.dataset,
)
print(
    f"Step 7: rendered state {pair_a_idx} vs state {pair_b_idx} -> {pair_out_dir}\n"
    f"  {trajectory_a.frames.__len__()} / {trajectory_b.frames.__len__()} frames per side\n"
    f"  mask pixels (a's changes, seen from b): {pair_result['mask_pixels_a_to_b']}\n"
    f"  mask pixels (b's changes, seen from a): {pair_result['mask_pixels_b_to_a']}"
)

# %%
# ---------------------------------------------------------------------------
# scenes-cd-meta: manifest, plans, trajectories, config and view-match caches.
# META_DATA_ROOT defaults to the debug folder.
# ---------------------------------------------------------------------------
from scenesmith.change_detection.dataset_writer import build_scene_meta  # noqa: E402

META_DATA_ROOT = REPO_ROOT / "tmp" / "scenesmith_cd_debug"

meta_dir = build_scene_meta(SCENE_DIR, states_dir, META_DATA_ROOT, cfg, navmesh, inventory, states)
print(f"scenes-cd-meta: wrote -> {meta_dir}")
for _p in sorted(meta_dir.iterdir()):
    print(f"  {_p.name}")

_n_states = len(states)
_expected_view_match_pairs = [(i, j) for i in range(_n_states) for j in range(i + 1, _n_states)]
_missing_view_matches = [
    (i, j)
    for i, j in _expected_view_match_pairs
    if not (meta_dir / f"view_match_default_{i:02d}{j:02d}.npz").exists()
]
print(f"view-match pairs expected: {len(_expected_view_match_pairs)}, missing: {_missing_view_matches}")
