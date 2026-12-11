"""House-level 2D walkable-polygon navmesh (rasterized for grid path planning).

Scenes ship no door objects, so doorways come from the room-geometry SDFs' wall collision
boxes: a wall split into two or more collision boxes has a floor-level doorway in each gap
(windows do not split the collision box).
"""

from __future__ import annotations

import dataclasses as dc
import heapq
import logging
import xml.etree.ElementTree as ET

from pathlib import Path
from typing import Literal

import numpy as np

from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

from scenesmith.change_detection.config import NavmeshConfig
from scenesmith.change_detection.scene_inventory import SceneInventory

console_logger = logging.getLogger(__name__)

WallDirection = Literal["north", "south", "east", "west"]
_OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}
# Local-frame outward axis for each wall direction, matching the room_geometry SDF convention
# observed in every example scene: north/south walls run along local X, east/west along local Y.
_WALL_AXIS = {"north": "x", "south": "x", "east": "y", "west": "y"}


@dc.dataclass
class WallGap:
    """A gap between two wall-collision segments -- a candidate doorway."""

    room_id: str
    direction: WallDirection
    world_center: np.ndarray  # (2,) world-frame XY.
    width: float


@dc.dataclass
class Doorway:
    """A matched pair of gaps from two different rooms' walls -- an interior doorway."""

    room_a: str
    room_b: str
    world_center: np.ndarray
    width: float
    direction: WallDirection
    """Direction as seen from room_a (room_b's is the opposite)."""


def _parse_room_geometry_sdf(
    sdf_path: Path,
) -> tuple[tuple[float, float], dict[WallDirection, list[tuple[float, float]]]]:
    """Floor size and per-wall collision segments of a `room_geometry_<room>.sdf`.

    Returns:
        (floor_size_xy, wall_segments), wall_segments[direction] = [(position_along_wall, width)]
        in room-local coordinates.
    """
    root = ET.parse(sdf_path).getroot()
    link = root.find(".//link")

    floor_collision = link.find("collision[@name='floor_collision']")
    floor_size_text = floor_collision.find("geometry/box/size").text
    floor_size = tuple(float(v) for v in floor_size_text.split()[:2])

    wall_segments: dict[WallDirection, list[tuple[float, float]]] = {
        "north": [],
        "south": [],
        "east": [],
        "west": [],
    }
    for collision in link.findall("collision"):
        name = collision.get("name", "")
        # Only interior walls have "<direction>_wall_collision[_N]" boxes.
        direction = next((d for d in wall_segments if name.startswith(f"{d}_wall_collision")), None)
        if direction is None:
            continue
        size = [float(v) for v in collision.find("geometry/box/size").text.split()]
        pose = [float(v) for v in collision.find("pose").text.split()]
        axis = _WALL_AXIS[direction]
        pos_along_wall = pose[0] if axis == "x" else pose[1]
        width = size[0] if axis == "x" else size[1]
        wall_segments[direction].append((pos_along_wall, width))

    return floor_size, wall_segments


def _find_wall_gaps(
    room_id: str, wall_segments: dict[WallDirection, list[tuple[float, float]]]
) -> list[tuple[WallDirection, float, float]]:
    """Gaps (position_along_wall, width) between a wall's sorted collision segments."""
    gaps: list[tuple[WallDirection, float, float]] = []
    for direction, segments in wall_segments.items():
        if len(segments) < 2:
            continue
        ordered = sorted(segments, key=lambda s: s[0])
        for (pos_a, width_a), (pos_b, width_b) in zip(ordered, ordered[1:]):
            gap_start = pos_a + width_a / 2
            gap_end = pos_b - width_b / 2
            if gap_end <= gap_start:
                continue  # Segments touch/overlap -- not an actual opening.
            gaps.append((direction, (gap_start + gap_end) / 2, gap_end - gap_start))
    return gaps


def _local_to_world_on_wall(
    direction: WallDirection, pos_along_wall: float, floor_size: tuple[float, float], room_offset: np.ndarray
) -> np.ndarray:
    """Convert a (direction, position-along-wall) gap location to world-frame XY."""
    half_w, half_d = floor_size[0] / 2, floor_size[1] / 2
    if direction == "north":
        local = np.array([pos_along_wall, half_d])
    elif direction == "south":
        local = np.array([pos_along_wall, -half_d])
    elif direction == "east":
        local = np.array([half_w, pos_along_wall])
    else:  # west
        local = np.array([-half_w, pos_along_wall])
    return local + room_offset


def _room_offsets_from_dmd(scene_dir: Path) -> dict[str, np.ndarray]:
    """World XY of each room center, from house.dmd.yaml's room frames."""
    from scenesmith.change_detection.scene_inventory import parse_dmd_yaml

    directives = parse_dmd_yaml(scene_dir / "combined_house" / "house.dmd.yaml")
    offsets: dict[str, np.ndarray] = {}
    for directive in directives:
        if "add_frame" not in directive:
            continue
        frame = directive["add_frame"]
        name = frame["name"]
        if not name.startswith("room_") or not name.endswith("_frame"):
            continue
        room_id = name[len("room_") : -len("_frame")]
        translation = frame["X_PF"]["translation"]
        offsets[room_id] = np.array(translation[:2], dtype=float)
    return offsets


def _match_doorways(gaps: list[WallGap], tolerance_m: float = 0.3) -> list[Doorway]:
    """Pair gaps of neighboring rooms that are the same doorway.

    Same doorway: world centers within `tolerance_m` and opposite walls. Unmatched gaps are
    exterior doors and are dropped.
    """
    doorways: list[Doorway] = []
    used = set()
    for i, gap_a in enumerate(gaps):
        if i in used:
            continue
        for j, gap_b in enumerate(gaps):
            if j <= i or j in used:
                continue
            if gap_a.room_id == gap_b.room_id:
                continue
            if _OPPOSITE[gap_a.direction] != gap_b.direction:
                continue
            if np.linalg.norm(gap_a.world_center - gap_b.world_center) > tolerance_m:
                continue
            doorways.append(
                Doorway(
                    room_a=gap_a.room_id,
                    room_b=gap_b.room_id,
                    world_center=(gap_a.world_center + gap_b.world_center) / 2,
                    width=min(gap_a.width, gap_b.width),
                    direction=gap_a.direction,
                )
            )
            used.add(i)
            used.add(j)
            break
    return doorways


@dc.dataclass
class HouseNavmesh:
    """2D walkable-polygon navmesh for one house, plus a rasterized grid for path planning."""

    walkable: Polygon | MultiPolygon
    meters_per_pixel: float
    grid: np.ndarray  # bool, True = walkable. grid[row, col].
    origin: np.ndarray  # (2,) world XY of grid[0, 0]'s cell center.
    doorways: list[Doorway]

    def components(self) -> list[Polygon]:
        if self.walkable.is_empty:
            return []
        if isinstance(self.walkable, MultiPolygon):
            return list(self.walkable.geoms)
        return [self.walkable]

    def is_navigable(self, point: np.ndarray) -> bool:
        x, y = point[0], point[1]
        return self.walkable.contains(_Point(x, y)) if not self.walkable.is_empty else False

    def clearance(self, point: np.ndarray) -> float:
        """Distance from `point` to the nearest non-walkable boundary (0 if outside)."""
        if not self.is_navigable(point):
            return 0.0
        return self.walkable.boundary.distance(_Point(point[0], point[1]))

    def snap(self, point: np.ndarray) -> np.ndarray:
        """Nearest walkable point to `point` (identity if already navigable)."""
        if self.is_navigable(point):
            return np.asarray(point, dtype=float)
        from shapely.ops import nearest_points

        nearest = nearest_points(self.walkable, _Point(point[0], point[1]))[0]
        return np.array([nearest.x, nearest.y])

    def random_point(self, rng: np.random.Generator) -> np.ndarray:
        """Uniformly sample a walkable point via rejection sampling against the bounding box."""
        minx, miny, maxx, maxy = self.walkable.bounds
        for _ in range(10_000):
            candidate = np.array([rng.uniform(minx, maxx), rng.uniform(miny, maxy)])
            if self.is_navigable(candidate):
                return candidate
        raise RuntimeError("Failed to sample a walkable point after 10000 attempts")

    def world_to_pixel(self, point: np.ndarray) -> tuple[int, int]:
        """World XY -> (row, col) in `self.grid`."""
        return self._world_to_pixel(point)

    def _world_to_pixel(self, point: np.ndarray) -> tuple[int, int]:
        col = int(round((point[0] - self.origin[0]) / self.meters_per_pixel))
        row = int(round((point[1] - self.origin[1]) / self.meters_per_pixel))
        return row, col

    def _pixel_to_world(self, row: int, col: int) -> np.ndarray:
        return self.origin + np.array([col, row]) * self.meters_per_pixel

    def shortest_path(self, a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
        """8-connected grid Dijkstra between two snapped points; ValueError if disconnected."""
        start = self._world_to_pixel(self.snap(a))
        goal = self._world_to_pixel(self.snap(b))
        n_rows, n_cols = self.grid.shape

        def in_bounds(r: int, c: int) -> bool:
            return 0 <= r < n_rows and 0 <= c < n_cols and self.grid[r, c]

        if not in_bounds(*start) or not in_bounds(*goal):
            raise ValueError("start/goal not on the walkable grid")

        dist = {start: 0.0}
        prev: dict[tuple[int, int], tuple[int, int]] = {}
        heap = [(0.0, start)]
        neighbors = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, np.sqrt(2)), (-1, 1, np.sqrt(2)), (1, -1, np.sqrt(2)), (1, 1, np.sqrt(2)),
        ]
        while heap:
            d, node = heapq.heappop(heap)
            if node == goal:
                break
            if d > dist.get(node, float("inf")):
                continue
            r, c = node
            for dr, dc_, cost in neighbors:
                nr, nc = r + dr, c + dc_
                if not in_bounds(nr, nc):
                    continue
                nd = d + cost
                if nd < dist.get((nr, nc), float("inf")):
                    dist[(nr, nc)] = nd
                    prev[(nr, nc)] = node
                    heapq.heappush(heap, (nd, (nr, nc)))

        if goal not in dist:
            raise ValueError("No path found between the given points (disconnected navmesh)")

        path_pixels = [goal]
        while path_pixels[-1] != start:
            path_pixels.append(prev[path_pixels[-1]])
        path_pixels.reverse()
        return [self._pixel_to_world(r, c) for r, c in path_pixels]


def _Point(x: float, y: float):
    from shapely.geometry import Point

    return Point(x, y)


def build_navmesh(
    scene_dir: Path,
    inventory: SceneInventory,
    config: NavmeshConfig | None = None,
) -> HouseNavmesh:
    """Build the walkable navmesh of a scene from its room SDFs and furniture footprints.

    Args:
        scene_dir: Scene root.
        inventory: The scene's SceneInventory.
        config: Navmesh settings; defaults to NavmeshConfig().
    """
    if config is None:
        config = NavmeshConfig()

    room_offsets = _room_offsets_from_dmd(scene_dir)
    room_geometry_dir = scene_dir / "room_geometry"

    room_polygons: dict[str, Polygon] = {}
    all_gaps: list[WallGap] = []
    for sdf_path in sorted(room_geometry_dir.glob("room_geometry_*.sdf")):
        room_id = sdf_path.stem[len("room_geometry_") :]
        offset = room_offsets.get(room_id)
        if offset is None:
            # Room geometry with no frame in house.dmd.yaml is a leftover (e.g. scene_190): skip it.
            console_logger.warning(
                f"{scene_dir.name}: room_geometry file for room_id={room_id!r} has no matching "
                "add_frame in house.dmd.yaml -- skipping (not part of the composed house)."
            )
            continue
        floor_size, wall_segments = _parse_room_geometry_sdf(sdf_path)
        half_w, half_d = floor_size[0] / 2, floor_size[1] / 2
        room_polygons[room_id] = box(
            offset[0] - half_w, offset[1] - half_d, offset[0] + half_w, offset[1] + half_d
        )
        for direction, pos, width in _find_wall_gaps(room_id, wall_segments):
            world_center = _local_to_world_on_wall(direction, pos, floor_size, offset)
            all_gaps.append(WallGap(room_id=room_id, direction=direction, world_center=world_center, width=width))

    doorways = _match_doorways(all_gaps)

    half_robot = config.robot_width_m / 2
    # Rugs and mats are "furniture" but walkable: skip objects only a few cm tall.
    thin_covering_z_extent_m = 0.02
    furniture_boxes = [
        box(*obj.bbox_min_world[:2], *obj.bbox_max_world[:2])
        for obj in inventory.objects.values()
        if obj.category == "furniture"
        and (obj.bbox_max_world[2] - obj.bbox_min_world[2]) > thin_covering_z_extent_m
    ]
    furniture_union = unary_union([b.buffer(half_robot) for b in furniture_boxes]) if furniture_boxes else None

    # Doorway corridors bridge the erosion gap between rooms; just 2 * half_robot deep (plus a
    # margin) so they do not reach furniture near the door.
    corridor_depth = config.robot_width_m + 0.1
    corridors = []
    for doorway in doorways:
        cx, cy = doorway.world_center
        half_width = doorway.width / 2
        if doorway.direction in ("north", "south"):
            corridors.append(box(cx - half_width, cy - corridor_depth / 2, cx + half_width, cy + corridor_depth / 2))
        else:
            corridors.append(box(cx - corridor_depth / 2, cy - half_width, cx + corridor_depth / 2, cy + half_width))
    corridor_union = unary_union(corridors) if corridors else None

    # Furniture next to a doorway must not narrow the corridor below one grid cell (seen on
    # scene_097), so the corridor is excluded from the obstacles.
    protected_furniture_union = (
        furniture_union.difference(corridor_union)
        if furniture_union is not None and corridor_union is not None
        else furniture_union
    )

    room_walkable = []
    for polygon in room_polygons.values():
        eroded = polygon.buffer(-half_robot)
        if eroded.is_empty:
            continue
        if protected_furniture_union is not None:
            eroded = eroded.difference(protected_furniture_union)
        room_walkable.append(eroded)

    walkable = unary_union(room_walkable + corridors)
    # Drop fragments under 1 m^2: too small to stand and look around in, and they only split
    # the navmesh into dead-end pockets.
    min_component_area_m2 = 1.0
    if isinstance(walkable, MultiPolygon):
        kept = [g for g in walkable.geoms if g.area >= min_component_area_m2]
        walkable = unary_union(kept) if kept else Polygon()

    # Rasterize for path planning.
    minx, miny, maxx, maxy = walkable.bounds
    pad = config.meters_per_pixel * 2
    minx, miny, maxx, maxy = minx - pad, miny - pad, maxx + pad, maxy + pad
    n_cols = max(1, int(np.ceil((maxx - minx) / config.meters_per_pixel)))
    n_rows = max(1, int(np.ceil((maxy - miny) / config.meters_per_pixel)))
    origin = np.array([minx, miny])

    grid = _rasterize(walkable, origin, config.meters_per_pixel, n_rows, n_cols)

    return HouseNavmesh(
        walkable=walkable,
        meters_per_pixel=config.meters_per_pixel,
        grid=grid,
        origin=origin,
        doorways=doorways,
    )


def _rasterize(
    walkable: Polygon | MultiPolygon, origin: np.ndarray, meters_per_pixel: float, n_rows: int, n_cols: int
) -> np.ndarray:
    """Boolean occupancy grid, True = walkable, via per-pixel-center point-in-polygon tests."""
    from shapely import prepare, points as shapely_points, contains

    prepared = walkable
    prepare(prepared)
    xs = origin[0] + np.arange(n_cols) * meters_per_pixel
    ys = origin[1] + np.arange(n_rows) * meters_per_pixel
    grid_x, grid_y = np.meshgrid(xs, ys)
    pts = shapely_points(grid_x.ravel(), grid_y.ravel())
    mask = contains(prepared, pts).reshape(n_rows, n_cols)
    return mask
