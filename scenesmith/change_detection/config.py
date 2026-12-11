"""Configuration of the SceneSmith-CD pipeline (`CDConfig`).

Defaults follow the HSSD-CD pipeline where the quantity is the same, adapted to SceneSmith's
Z-up Drake world. `CDConfig.load(path)` merges a partial YAML into the bundled default.
"""

from __future__ import annotations

import dataclasses as dc

from pathlib import Path
from typing import Any

import yaml

_DEFAULT_CONFIG_PATH = Path(__file__).parent / "configs" / "scenesmith_cd_default.yaml"


@dc.dataclass
class CameraConfig:
    """Camera shared by coverage planning and rendering, so both agree on what is visible."""

    eye_height_m: float = 1.5
    hfov_degrees: float = 90.0
    planning_resolution: tuple[int, int] = (256, 256)
    render_resolution: tuple[int, int] = (512, 512)


@dc.dataclass
class SamplingConfig:
    """Object-removal state sampling."""

    num_states: int = 3
    keep_ratio: float = 0.75
    min_pairwise_diff: float = 0.15
    seed: int = 0
    max_resample_attempts: int = 20


@dc.dataclass
class InventoryConfig:
    """Support-DAG inference from world AABBs (house.dmd.yaml has no parent field).

    An object rests on another if its footprint overlaps the other's top by `min_xy_overlap_ratio`
    and its bottom is within `stack_z_tolerance_m` of that top.
    """

    stack_z_tolerance_m: float = 0.05
    min_xy_overlap_ratio: float = 0.5

    # Pass 3: elevated overlap, for objects resting below a parent's bbox top (e.g. a drawer unit
    # with a raised back panel); see scene_inventory._find_elevated_overlap_parent.
    min_elevated_overlap_ratio: float = 0.9
    min_elevation_m: float = 0.15


@dc.dataclass
class NavmeshConfig:
    """2D walkable-polygon navmesh parameters."""

    robot_width_m: float = 0.15
    """Square robot footprint side length; 0.15 keeps narrow rooms (e.g. scene_097's bedroom)
    connected after furniture is buffered by half of it."""

    meters_per_pixel: float = 0.05
    min_clearance_m: float = 0.3


@dc.dataclass
class CoveragePlanConfig:
    spacing_m: float = 1.5
    yaw_count: int = 8
    pitch_degrees: tuple[float, float, float] = (-20.0, 0.0, 20.0)
    min_pixels: int = 200
    target_fraction: float = 0.90
    max_extra: int = 200
    use_ortools_set_cover: bool = True
    use_ortools_routing: bool = False
    set_cover_time_limit_s: float = 10.0


@dc.dataclass
class TrajectoryConfig:
    walk_step_m: float = 0.15
    rotation_step_deg: float = 10.0
    dwell_frames: int = 2
    fps: float = 30.0
    face_forward_before_move: bool = True


@dc.dataclass
class DatasetConfig:
    overlay: bool = True
    jpeg_quality: int = 95


@dc.dataclass
class ViewMatchConfig:
    """Cross-trajectory frame matching (view_matching.py); same defaults as HSSD-CD.

    The grid resolution is `NavmeshConfig.meters_per_pixel`.
    """

    k: int = 5
    max_line_len_px: float = 200.0
    combine_alpha: float = 0.7
    pose_dist_scale_m: float = 2.0
    pose_angle_scale_deg: float = 60.0


@dc.dataclass
class CDConfig:
    """Top-level SceneSmith-CD pipeline configuration."""

    camera: CameraConfig = dc.field(default_factory=CameraConfig)
    sampling: SamplingConfig = dc.field(default_factory=SamplingConfig)
    inventory: InventoryConfig = dc.field(default_factory=InventoryConfig)
    navmesh: NavmeshConfig = dc.field(default_factory=NavmeshConfig)
    coverage_plan: CoveragePlanConfig = dc.field(default_factory=CoveragePlanConfig)
    trajectory: TrajectoryConfig = dc.field(default_factory=TrajectoryConfig)
    dataset: DatasetConfig = dc.field(default_factory=DatasetConfig)
    view_match: ViewMatchConfig = dc.field(default_factory=ViewMatchConfig)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "CDConfig":
        """Load a (possibly partial) YAML over the bundled defaults; None gives the defaults."""
        merged: dict[str, Any] = _load_yaml(_DEFAULT_CONFIG_PATH)
        if path is not None:
            override = _load_yaml(Path(path))
            merged = _deep_merge(merged, override)
        return _from_dict(merged)


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return data or {}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge `override` into `base` recursively; unknown keys raise (they are usually typos)."""
    result = dict(base)
    for key, value in override.items():
        if key not in base:
            raise ValueError(f"Unknown config key {key!r} (not present in default config)")
        if isinstance(value, dict) and isinstance(base[key], dict):
            result[key] = _deep_merge(base[key], value)
        else:
            result[key] = value
    return result


def _from_dict(data: dict[str, Any]) -> CDConfig:
    def _tuple_fields(section_cls: type, section_data: dict[str, Any]) -> dict[str, Any]:
        # YAML lists need to become tuples for the fixed-size fields above.
        out = dict(section_data)
        for f in dc.fields(section_cls):
            if f.type in ("tuple[int, int]",) and f.name in out:
                out[f.name] = tuple(out[f.name])
            elif f.name == "pitch_degrees" and f.name in out:
                out[f.name] = tuple(out[f.name])
        return out

    return CDConfig(
        camera=CameraConfig(**_tuple_fields(CameraConfig, data["camera"])),
        sampling=SamplingConfig(**data["sampling"]),
        inventory=InventoryConfig(**data["inventory"]),
        navmesh=NavmeshConfig(**data["navmesh"]),
        coverage_plan=CoveragePlanConfig(**_tuple_fields(CoveragePlanConfig, data["coverage_plan"])),
        trajectory=TrajectoryConfig(**data["trajectory"]),
        dataset=DatasetConfig(**data["dataset"]),
        view_match=ViewMatchConfig(**data["view_match"]),
    )
