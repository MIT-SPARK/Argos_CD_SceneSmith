"""Render two states of a scene and their change masks (RGB frames, masks, overlays, manifest).

As in HSSD-CD, the change is decided from the kept-object sets before rendering:
    changed for A = kept_A - kept_B,   changed for B = kept_B - kept_A
and each side's mask comes from its own label render, so the two states may use different
trajectories.
"""

from __future__ import annotations

import dataclasses as dc
import json

from pathlib import Path

import cv2
import numpy as np

from pydrake.common.eigen_geometry import Quaternion
from pydrake.math import RigidTransform, RotationMatrix

from scenesmith.change_detection.config import DatasetConfig
from scenesmith.change_detection.sample_scene_states import SceneState
from scenesmith.change_detection.trajectories import Trajectory
from scenesmith.change_detection.trajectory_renderer import (
    RESERVED_CHANGE_LABEL,
    RendererCache,
    build_trajectory_renderer,
    compute_change_mask,
)

_OVERLAY_ALPHA = 0.5
_OVERLAY_COLOR = np.array([255, 0, 0], dtype=np.float32)  # Red.


@dc.dataclass
class PairManifestEntry:
    scene_handle_a: str
    scene_handle_b: str
    trajectory_a_frames: int
    trajectory_b_frames: int
    change_semantic_id: int
    num_kept_a: int
    num_kept_b: int


def render_state_rgb(
    scene_dir: Path,
    state_dmd_path: Path,
    trajectory: Trajectory,
    render_resolution: tuple[int, int],
    output_dir: Path,
    state_index: int,
    config: DatasetConfig,
    renderer_cache: RendererCache | None = None,
) -> tuple[Path, list[np.ndarray], list[np.ndarray], dict]:
    """Render a state's RGB once into `scene{i}_frames/scene{i}_%04d.jpg`.

    Returns `(frames_dir, color_frames, label_frames, label_map)`; the label frames let every pair
    of this state compute its mask without re-rendering (`write_change_mask_frames`).

    Args:
        renderer_cache: Shared cache to get the renderer from (the owner closes it); by default a
            private renderer is built and closed here.
    """
    name_prefix = f"scene{state_index}"
    frames_dir = output_dir / f"{name_prefix}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    owns_cache = renderer_cache is None
    cache = renderer_cache if renderer_cache is not None else RendererCache()
    cache_key = (str(state_dmd_path), render_resolution)

    color_frames: list[np.ndarray] = []
    label_frames: list[np.ndarray] = []
    try:
        renderer = cache.get_or_build(
            cache_key,
            lambda: build_trajectory_renderer(
                state_dmd_path,
                scene_dir,
                width=render_resolution[0],
                height=render_resolution[1],
                hfov_degrees=trajectory.hfov_degrees,
            ),
        )
        for i, frame in enumerate(trajectory.frames):
            q = Quaternion(wxyz=frame.rotation_wxyz)
            pose = RigidTransform(RotationMatrix(q), np.array(frame.position))
            rendered = renderer.render(pose)

            color_bgr = cv2.cvtColor(rendered.color[:, :, :3], cv2.COLOR_RGB2BGR)
            cv2.imwrite(
                str(frames_dir / f"{name_prefix}_{i:04d}.jpg"),
                color_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality],
            )
            color_frames.append(rendered.color[:, :, :3].copy())
            label_frames.append(rendered.label.copy())
        label_map = renderer.label_map
    finally:
        if owns_cache:
            cache.close_all()
        else:
            cache.release(cache_key)

    return frames_dir, color_frames, label_frames, label_map


def write_change_mask_frames(
    color_frames: list[np.ndarray],
    label_frames: list[np.ndarray],
    label_map: dict,
    changed_stable_ids: set[str],
    render_resolution: tuple[int, int],
    fps: float,
    output_dir: Path,
    name_prefix: str,
    config: DatasetConfig,
) -> int:
    """Write one directed pair's `change_mask_<name_prefix>_frames/` and overlay mp4 from a state's
    cached color and label frames. Returns the total number of mask pixels.
    """
    mask_frames_dir = output_dir / f"change_mask_{name_prefix}_frames"
    mask_frames_dir.mkdir(parents=True, exist_ok=True)

    overlay_writer = None
    if config.overlay:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        overlay_writer = cv2.VideoWriter(
            str(output_dir / f"change_mask_{name_prefix}_overlay.mp4"),
            fourcc,
            fps,
            render_resolution,
        )

    mask_pixel_total = 0
    for i, (color, label) in enumerate(zip(color_frames, label_frames)):
        mask = compute_change_mask(label, label_map, changed_stable_ids)
        mask_pixel_total += int((mask > 0).sum())
        mask_3ch = np.stack([mask, mask, mask], axis=-1)
        cv2.imwrite(
            str(mask_frames_dir / f"change_mask_{name_prefix}_{i:04d}.jpg"),
            mask_3ch,
            [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality],
        )

        if overlay_writer is not None:
            overlay = color.astype(np.float32).copy()
            mask_bool = mask > 0
            overlay[mask_bool] = (
                overlay[mask_bool] * (1 - _OVERLAY_ALPHA) + _OVERLAY_COLOR * _OVERLAY_ALPHA
            )
            overlay_writer.write(cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR))

    if overlay_writer is not None:
        overlay_writer.release()

    return mask_pixel_total


def render_change_masks_for_pair(
    scene_id: str,
    scene_dir: Path,
    states_dir: Path,
    state_a: SceneState,
    state_b: SceneState,
    trajectory_a: Trajectory,
    trajectory_b: Trajectory,
    render_resolution: tuple[int, int],
    output_dir: Path,
    config: DatasetConfig,
    renderer_cache: RendererCache | None = None,
    state_render_cache: dict[int, tuple[Path, list[np.ndarray], list[np.ndarray], dict]] | None = None,
) -> dict:
    """Render both states of a pair into `output_dir`; returns (and appends to `manifest.json`) the
    pair's manifest entry.

    Args:
        renderer_cache: Shared `RendererCache` across a scene's pairs (owner reserves and closes).
        state_render_cache: Dict shared across a scene's pairs so each state's RGB is rendered once.

    Layout:
        sceneI_frames/sceneI_%04d.jpg               state I's RGB
        change_mask_sceneI_to_sceneJ_frames/        mask on state I's frames (objects I has, J lacks)
        change_mask_sceneI_to_sceneJ_overlay.mp4    for viewing only
        manifest.json                               per-pair entries "I_vs_J"
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    idx_a, idx_b = state_a.state_index, state_b.state_index

    changed_for_a = state_a.kept_ids - state_b.kept_ids
    changed_for_b = state_b.kept_ids - state_a.kept_ids

    dmd_a = states_dir / f"state_{idx_a:02d}" / "house.dmd.yaml"
    dmd_b = states_dir / f"state_{idx_b:02d}" / "house.dmd.yaml"

    state_cache = state_render_cache if state_render_cache is not None else {}

    def _get_state_render(state_index: int, dmd_path: Path, trajectory: Trajectory):
        if state_index not in state_cache:
            state_cache[state_index] = render_state_rgb(
                scene_dir, dmd_path, trajectory, render_resolution, output_dir, state_index,
                config, renderer_cache=renderer_cache,
            )
        return state_cache[state_index]

    _frames_dir_a, colors_a, labels_a, label_map_a = _get_state_render(idx_a, dmd_a, trajectory_a)
    _frames_dir_b, colors_b, labels_b, label_map_b = _get_state_render(idx_b, dmd_b, trajectory_b)

    name_a_to_b = f"scene{idx_a}_to_scene{idx_b}"
    name_b_to_a = f"scene{idx_b}_to_scene{idx_a}"

    mask_pixels_a = write_change_mask_frames(
        colors_a, labels_a, label_map_a, changed_for_a, render_resolution, trajectory_a.fps,
        output_dir, name_b_to_a, config,
    )
    mask_pixels_b = write_change_mask_frames(
        colors_b, labels_b, label_map_b, changed_for_b, render_resolution, trajectory_b.fps,
        output_dir, name_a_to_b, config,
    )

    entry = PairManifestEntry(
        scene_handle_a=f"{scene_id}__state_{idx_a:02d}",
        scene_handle_b=f"{scene_id}__state_{idx_b:02d}",
        trajectory_a_frames=len(trajectory_a.frames),
        trajectory_b_frames=len(trajectory_b.frames),
        change_semantic_id=RESERVED_CHANGE_LABEL,
        num_kept_a=len(state_a.kept_ids),
        num_kept_b=len(state_b.kept_ids),
    )

    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"pairs": {}}
    manifest["pairs"][f"{idx_a}_vs_{idx_b}"] = dc.asdict(entry)
    manifest_path.write_text(json.dumps(manifest, indent=2))

    return {
        **dc.asdict(entry),
        "mask_pixels_a_to_b": mask_pixels_b,  # A's changed-set, as seen from B's render.
        "mask_pixels_b_to_a": mask_pixels_a,  # B's changed-set, as seen from A's render.
    }
