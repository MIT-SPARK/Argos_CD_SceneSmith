"""Parse a scene's `combined_house/house.dmd.yaml` into an object list and a support DAG.

The example scenes ship no `house_state.json`, so there is no recorded "rests on" relation; the
support DAG is inferred from world AABB overlap. The directive helpers are a small port of
`scripts/export_scene_to_mujoco.py`'s, which needs `mujoco` (not in the main environment).
"""

from __future__ import annotations

import dataclasses as dc
import xml.etree.ElementTree as ET

from pathlib import Path
from typing import Any

import numpy as np
import trimesh
import yaml

from pydrake.math import RigidTransform, RotationMatrix
from pydrake.common.eigen_geometry import AngleAxis

from scenesmith.change_detection.config import InventoryConfig

CATEGORIES = ("furniture", "wall_mounted", "ceiling_mounted", "manipuland")
"""Object categories, named after the stage folders under ``generated_assets/``."""

# Only objects in these categories can themselves HAVE a parent; wall/ceiling-mounted objects are
# always roots (welded directly to a wall/ceiling frame, never resting on something else).
SUPPORTING_CATEGORIES = ("furniture", "manipuland")

# Categories that can be a parent. Wall-mounted shelves hold manipulands too (e.g. scene_047);
# nothing rests on ceiling fixtures.
PARENT_CANDIDATE_CATEGORIES = ("furniture", "manipuland", "wall_mounted")


@dc.dataclass
class InventoryObject:
    """A single object in the scene inventory."""

    stable_id: str
    """The dmd.yaml ``add_model`` name, e.g. 'bedroom_nightstand_0'. Unique within the house."""

    category: str
    """One of CATEGORIES, taken from the asset path bucket."""

    room_id: str
    """Room this object belongs to (from its parent frame name)."""

    asset_path: Path
    """Path to the object's SDF file."""

    world_transform: RigidTransform
    """Object pose in world (house) frame."""

    bbox_min_world: np.ndarray
    """World-frame AABB min corner, shape (3,)."""

    bbox_max_world: np.ndarray
    """World-frame AABB max corner, shape (3,)."""

    parent_id: str | None = None
    """stable_id of the object this one rests on, or None if resting on the floor
    (root of its support-DAG tree)."""


@dc.dataclass
class SceneInventory:
    """Full per-house inventory: flat object list + support DAG (parent pointers)."""

    scene_id: str
    objects: dict[str, InventoryObject]
    """stable_id -> InventoryObject."""

    def roots(self) -> list[str]:
        """stable_ids with no parent (resting directly on the floor)."""
        return [sid for sid, obj in self.objects.items() if obj.parent_id is None]

    def children(self, stable_id: str) -> list[str]:
        """stable_ids of objects directly resting on ``stable_id``."""
        return [
            sid for sid, obj in self.objects.items() if obj.parent_id == stable_id
        ]

    def subtree(self, stable_id: str) -> list[str]:
        """``stable_id`` plus every object transitively resting on it (DFS, includes root)."""
        out = [stable_id]
        for child in self.children(stable_id):
            out.extend(self.subtree(child))
        return out

    def ancestors(self, stable_id: str) -> list[str]:
        """Parent chain from ``stable_id`` up to (excluding) the root, nearest first."""
        out = []
        current = self.objects[stable_id].parent_id
        while current is not None:
            out.append(current)
            current = self.objects[current].parent_id
        return out

    def has_cycle(self) -> bool:
        """True if any object's parent chain fails to terminate (defensive; should never fire --
        _assign_parents structurally rules out cycles via the strict bottom-Z partial order)."""
        for stable_id in self.objects:
            seen = {stable_id}
            current = self.objects[stable_id].parent_id
            while current is not None:
                if current in seen:
                    return True
                seen.add(current)
                current = self.objects[current].parent_id
        return False


# --------------------------------------------------------------------------------------------
# DMD YAML parsing (a port of export_scene_to_mujoco.py's directive helpers).
# --------------------------------------------------------------------------------------------


def _angle_axis_constructor(loader: yaml.SafeLoader, node: yaml.Node) -> dict:
    return {"!AngleAxis": loader.construct_mapping(node)}


def parse_dmd_yaml(dmd_path: Path) -> list[dict]:
    """Parse a Drake Model Directive YAML file into its raw directive list."""
    yaml.SafeLoader.add_constructor("!AngleAxis", _angle_axis_constructor)
    with open(dmd_path) as f:
        data = yaml.safe_load(f)
    return data.get("directives", []) if data else []


def _rotation_from_angle_axis(angle_axis_data: dict) -> RotationMatrix:
    angle_rad = np.deg2rad(float(angle_axis_data["angle_deg"]))
    axis = np.array(angle_axis_data["axis"], dtype=float)
    axis = axis / np.linalg.norm(axis)
    return RotationMatrix(AngleAxis(angle=angle_rad, axis=axis))


def _transform_from_translation_rotation(data: dict) -> RigidTransform:
    """Parse a dmd.yaml transform block: {translation: [x,y,z], rotation: !AngleAxis{...}}."""
    translation = np.array(data.get("translation", [0.0, 0.0, 0.0]), dtype=float)
    rotation_data = data.get("rotation")
    if rotation_data is None:
        return RigidTransform(p=translation)
    angle_axis_data = rotation_data["!AngleAxis"]
    rotation = _rotation_from_angle_axis(angle_axis_data)
    return RigidTransform(R=rotation, p=translation)


def _category_from_path(asset_path: str) -> str:
    """Pipeline-stage category from an asset path ('.../generated_assets/furniture/...' -> 'furniture')."""
    parts = Path(asset_path).parts
    for i, part in enumerate(parts):
        if part == "generated_assets" and i + 1 < len(parts):
            candidate = parts[i + 1]
            if candidate in CATEGORIES:
                return candidate
    raise ValueError(f"Could not infer category from asset path: {asset_path}")


def _resolve_scene_uri(uri: str, scene_dir: Path) -> Path:
    """Resolve a 'package://scene/...' or plain-relative dmd.yaml file URI to a filesystem path."""
    if uri.startswith("package://scene/"):
        return scene_dir / uri[len("package://scene/") :]
    if uri.startswith("file://"):
        return Path(uri[len("file://") :])
    return scene_dir / uri


# --------------------------------------------------------------------------------------------
# Inventory construction
# --------------------------------------------------------------------------------------------


def load_scene_inventory(
    scene_dir: Path,
    scene_id: str | None = None,
    config: InventoryConfig | None = None,
) -> SceneInventory:
    """Parse `<scene_dir>/combined_house/house.dmd.yaml` into a SceneInventory.

    Args:
        scene_dir: Scene root, e.g. '.../House/scene_047'.
        scene_id: Id stored on the inventory; defaults to `scene_dir.name`.
        config: Support-inference tolerances; defaults to InventoryConfig().
    """
    if config is None:
        config = InventoryConfig()
    if scene_id is None:
        scene_id = scene_dir.name

    dmd_path = scene_dir / "combined_house" / "house.dmd.yaml"
    directives = parse_dmd_yaml(dmd_path)

    # Resolve the world transform of every add_frame (house_frame -> room_*_frame) in order.
    frame_transforms: dict[str, RigidTransform] = {"world": RigidTransform()}
    for directive in directives:
        if "add_frame" not in directive:
            continue
        frame = directive["add_frame"]
        name = frame["name"]
        x_pf = frame["X_PF"]
        base_frame = x_pf.get("base_frame", "world")
        base_transform = frame_transforms.get(base_frame, RigidTransform())
        local_transform = _transform_from_translation_rotation(x_pf)
        frame_transforms[name] = base_transform @ local_transform

    # Pass 2: index add_weld directives by child model name (a model is welded at most once).
    welds_by_model: dict[str, dict] = {}
    for directive in directives:
        if "add_weld" not in directive:
            continue
        weld = directive["add_weld"]
        child = weld.get("child", "")
        if "::" not in child:
            continue
        model_name = child.split("::", 1)[0]
        welds_by_model[model_name] = weld

    # Pass 3: build InventoryObjects for every add_model that is an actual scene object (skip
    # room_geometry_* models, which are the room shells, not scene objects).
    objects: dict[str, InventoryObject] = {}
    for directive in directives:
        if "add_model" not in directive:
            continue
        model = directive["add_model"]
        name = model["name"]
        if name.startswith("room_geometry_"):
            continue

        file_uri = model["file"]
        category = _category_from_path(file_uri)
        # room_id is the path segment right after the scene dir, e.g. 'room_bedroom' -> 'bedroom'.
        room_id = _room_id_from_asset_path(file_uri)
        asset_path = _resolve_scene_uri(file_uri, scene_dir)
        if not asset_path.exists():
            raise FileNotFoundError(f"Asset SDF not found for '{name}': {asset_path}")

        weld = welds_by_model.get(name)
        if "default_free_body_pose" in model:
            free_body_pose = model["default_free_body_pose"]
            # Single-link free body pose keyed by link name, e.g. {"base_link": {...}}.
            link_name, pose_data = next(iter(free_body_pose.items()))
            base_frame = pose_data.get("base_frame", "world")
            base_transform = frame_transforms.get(base_frame, RigidTransform())
            local_transform = _transform_from_translation_rotation(pose_data)
            world_transform = base_transform @ local_transform
        elif weld is not None:
            parent_frame_name = weld["parent"]
            base_transform = frame_transforms.get(parent_frame_name, RigidTransform())
            if "X_PC" in weld:
                local_transform = _transform_from_translation_rotation(weld["X_PC"])
            else:
                local_transform = RigidTransform()
            world_transform = base_transform @ local_transform
        else:
            raise ValueError(
                f"Object '{name}' has neither default_free_body_pose nor add_weld; "
                "cannot determine its world pose."
            )

        bbox_min_local, bbox_max_local = _get_asset_local_bbox_zup(asset_path)
        bbox_min_world, bbox_max_world = _world_aabb(
            world_transform, bbox_min_local, bbox_max_local
        )

        objects[name] = InventoryObject(
            stable_id=name,
            category=category,
            room_id=room_id,
            asset_path=asset_path,
            world_transform=world_transform,
            bbox_min_world=bbox_min_world,
            bbox_max_world=bbox_max_world,
        )

    _assign_parents(objects, config)

    return SceneInventory(scene_id=scene_id, objects=objects)


def _room_id_from_asset_path(asset_path: str) -> str:
    for part in Path(asset_path).parts:
        if part.startswith("room_") and part != "room_geometry":
            return part[len("room_") :]
    raise ValueError(f"Could not infer room_id from asset path: {asset_path}")


# glTF is Y-up; Drake rotates meshes to Z-up when loading an SDF but trimesh does not.
# Mapping (as in coordinate_utils.blender_axis_to_glb_axis): GLB (X, Y, Z) -> Z-up (X, -Z, Y).
_GLB_TO_ZUP = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ]
)


def _get_asset_local_bbox_zup(sdf_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Object-local Z-up AABB of an SDF's visual meshes, with mesh scale and glTF Y-up applied.

    Vertices of every `<link>` are combined: articulated furniture splits its mesh across links
    (doors, drawers, body), and reading only the first link gave a box of one panel. Links have no
    per-link `<pose>` in these assets, so plain concatenation is correct.
    """
    tree = ET.parse(sdf_path)
    root = tree.getroot()
    mesh_elems = root.findall(".//link/visual/geometry/mesh")
    if not mesh_elems:
        raise ValueError(f"No <visual><geometry><mesh> found in {sdf_path}")

    all_vertices_zup = []
    for mesh_elem in mesh_elems:
        uri_elem = mesh_elem.find("uri")
        if uri_elem is None or not uri_elem.text:
            raise ValueError(f"Visual mesh has no <uri> in {sdf_path}")
        mesh_path = sdf_path.parent / uri_elem.text.strip()

        scale_elem = mesh_elem.find("scale")
        scale = (
            np.array([float(v) for v in scale_elem.text.split()])
            if scale_elem is not None and scale_elem.text
            else np.ones(3)
        )

        loaded = trimesh.load(mesh_path, force="mesh")
        if isinstance(loaded, trimesh.Scene):
            loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
        vertices_glb = loaded.vertices * scale
        all_vertices_zup.append(vertices_glb @ _GLB_TO_ZUP.T)

    vertices_zup = np.concatenate(all_vertices_zup, axis=0)
    return vertices_zup.min(axis=0), vertices_zup.max(axis=0)


def _world_aabb(
    transform: RigidTransform, bbox_min_local: np.ndarray, bbox_max_local: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a local-frame AABB into a world-frame AABB (re-enclosing all 8 corners)."""
    corners_local = np.array(
        [
            [x, y, z]
            for x in (bbox_min_local[0], bbox_max_local[0])
            for y in (bbox_min_local[1], bbox_max_local[1])
            for z in (bbox_min_local[2], bbox_max_local[2])
        ]
    )
    corners_world = np.array([transform @ corner for corner in corners_local])
    return corners_world.min(axis=0), corners_world.max(axis=0)


def _xy_overlap_ratio(
    bbox_min_a: np.ndarray, bbox_max_a: np.ndarray, bbox_min_b: np.ndarray, bbox_max_b: np.ndarray
) -> float:
    """Fraction of object A's XY footprint area covered by the A/B intersection."""
    ix_min = max(bbox_min_a[0], bbox_min_b[0])
    ix_max = min(bbox_max_a[0], bbox_max_b[0])
    iy_min = max(bbox_min_a[1], bbox_min_b[1])
    iy_max = min(bbox_max_a[1], bbox_max_b[1])
    if ix_max <= ix_min or iy_max <= iy_min:
        return 0.0
    intersection_area = (ix_max - ix_min) * (iy_max - iy_min)
    area_a = (bbox_max_a[0] - bbox_min_a[0]) * (bbox_max_a[1] - bbox_min_a[1])
    if area_a <= 0:
        return 0.0
    return intersection_area / area_a


_FLOOR_LEVEL_EPS_M = 0.05
"""Unparented objects below this height rest on the floor; higher ones get passes 2 and 3."""


def _assign_parents(objects: dict[str, InventoryObject], config: InventoryConfig) -> None:
    """Infer each object's support parent from world AABBs, in place.

    1. Top surface: the parent's top is at or just below the child's bottom (within
       `stack_z_tolerance_m`) and covers `min_xy_overlap_ratio` of its footprint; highest top wins.
    2. Containment: the parent's bounding volume contains the child (items on internal shelves
       of wardrobes or bookcases); smallest footprint wins. Closed cabinets need no special case:
       their contents are simply never visible to the coverage planner.
    3. Elevated overlap: the parent's Z-span contains only the child's bottom, with
       `min_elevated_overlap_ratio` footprint overlap and the child at least `min_elevation_m`
       above the parent's base (e.g. items on a nightstand whose bbox top is a raised back panel).
    Wall- and ceiling-mounted objects are always roots.
    """
    # Pass 1 is order-independent; passes 2 and 3 only see objects still unparented, so each
    # pass runs over all objects before the next.
    for obj in objects.values():
        if obj.category not in SUPPORTING_CATEGORIES:
            obj.parent_id = None
            continue
        obj.parent_id = _find_top_surface_parent(obj, objects, config)

    for obj in objects.values():
        if obj.category not in SUPPORTING_CATEGORIES or obj.parent_id is not None:
            continue
        if obj.bbox_min_world[2] < _FLOOR_LEVEL_EPS_M:
            continue  # Legitimately on the floor -- not a containment candidate.
        obj.parent_id = _find_containing_parent(obj, objects, config)

    for obj in objects.values():
        if obj.category not in SUPPORTING_CATEGORIES or obj.parent_id is not None:
            continue
        if obj.bbox_min_world[2] < _FLOOR_LEVEL_EPS_M:
            continue  # Legitimately on the floor -- not an elevated-overlap candidate.
        obj.parent_id = _find_elevated_overlap_parent(obj, objects, config)


def _find_top_surface_parent(
    obj: InventoryObject, objects: dict[str, InventoryObject], config: InventoryConfig
) -> str | None:
    obj_bottom_z = obj.bbox_min_world[2]
    best_candidate: str | None = None
    best_top_z = -float("inf")
    for other_id, other in objects.items():
        if other_id == obj.stable_id:
            continue
        if other.room_id != obj.room_id:
            continue
        if other.category not in PARENT_CANDIDATE_CATEGORIES:
            continue
        # The parent must start strictly lower, which rules out 2-cycles.
        if other.bbox_min_world[2] >= obj_bottom_z:
            continue
        other_top_z = other.bbox_max_world[2]
        # Candidate's top must be at/just-below O's bottom, not appreciably above it (that
        # would mean O is embedded in/below C, not resting on it).
        if not (
            obj_bottom_z - config.stack_z_tolerance_m
            <= other_top_z
            <= obj_bottom_z + config.stack_z_tolerance_m
        ):
            continue
        overlap = _xy_overlap_ratio(
            obj.bbox_min_world, obj.bbox_max_world, other.bbox_min_world, other.bbox_max_world
        )
        if overlap < config.min_xy_overlap_ratio:
            continue
        if other_top_z > best_top_z:
            best_top_z = other_top_z
            best_candidate = other_id
    return best_candidate


def _find_containing_parent(
    obj: InventoryObject, objects: dict[str, InventoryObject], config: InventoryConfig
) -> str | None:
    """Fallback pass 2: smallest-XY-area candidate whose bounding volume contains `obj`."""
    obj_bottom_z = obj.bbox_min_world[2]
    obj_top_z = obj.bbox_max_world[2]
    best_candidate: str | None = None
    best_area = float("inf")
    for other_id, other in objects.items():
        if other_id == obj.stable_id:
            continue
        if other.room_id != obj.room_id:
            continue
        if other.category not in PARENT_CANDIDATE_CATEGORIES:
            continue
        # Same strict-partial-order-on-bottom-Z cycle prevention as pass 1.
        if other.bbox_min_world[2] >= obj_bottom_z:
            continue
        other_bottom_z, other_top_z = other.bbox_min_world[2], other.bbox_max_world[2]
        if not (other_bottom_z <= obj_bottom_z and obj_top_z <= other_top_z + config.stack_z_tolerance_m):
            continue
        overlap = _xy_overlap_ratio(
            obj.bbox_min_world, obj.bbox_max_world, other.bbox_min_world, other.bbox_max_world
        )
        if overlap < config.min_xy_overlap_ratio:
            continue
        area = (other.bbox_max_world[0] - other.bbox_min_world[0]) * (
            other.bbox_max_world[1] - other.bbox_min_world[1]
        )
        if area < best_area:
            best_area = area
            best_candidate = other_id
    return best_candidate


def _find_elevated_overlap_parent(
    obj: InventoryObject, objects: dict[str, InventoryObject], config: InventoryConfig
) -> str | None:
    """Pass 3 (see `_assign_parents`): smallest candidate whose Z-span contains `obj`'s bottom,
    with near-total footprint overlap and `obj` elevated above the candidate's base.
    """
    obj_bottom_z = obj.bbox_min_world[2]
    best_candidate: str | None = None
    best_area = float("inf")
    for other_id, other in objects.items():
        if other_id == obj.stable_id:
            continue
        if other.room_id != obj.room_id:
            continue
        if other.category not in PARENT_CANDIDATE_CATEGORIES:
            continue
        # Same strict-partial-order-on-bottom-Z cycle prevention as passes 1-2.
        if other.bbox_min_world[2] >= obj_bottom_z:
            continue
        other_bottom_z, other_top_z = other.bbox_min_world[2], other.bbox_max_world[2]
        # Candidate's Z-span must contain O's bottom (with tolerance slack), but O's top is
        # unconstrained -- this is the whole point of this pass vs. pass 2.
        if not (
            other_bottom_z - config.stack_z_tolerance_m
            <= obj_bottom_z
            <= other_top_z + config.stack_z_tolerance_m
        ):
            continue
        # Require elevation, or a floor-standing object next to the candidate would match.
        if obj_bottom_z < other_bottom_z + config.min_elevation_m:
            continue
        overlap = _xy_overlap_ratio(
            obj.bbox_min_world, obj.bbox_max_world, other.bbox_min_world, other.bbox_max_world
        )
        if overlap < config.min_elevated_overlap_ratio:
            continue
        area = (other.bbox_max_world[0] - other.bbox_min_world[0]) * (
            other.bbox_max_world[1] - other.bbox_min_world[1]
        )
        if area < best_area:
            best_area = area
            best_candidate = other_id
    return best_candidate


def dump_support_tree(inventory: SceneInventory) -> str:
    """Render the support DAG as an indented text tree, one root subtree per top-level object."""
    lines: list[str] = []

    def _visit(stable_id: str, depth: int) -> None:
        obj = inventory.objects[stable_id]
        lines.append(
            "  " * depth
            + f"{stable_id} [{obj.category}, room={obj.room_id}, "
            + f"z=({obj.bbox_min_world[2]:.2f}, {obj.bbox_max_world[2]:.2f})]"
        )
        for child in sorted(inventory.children(stable_id)):
            _visit(child, depth + 1)

    for root in sorted(inventory.roots()):
        _visit(root, 0)

    return "\n".join(lines) + "\n"
