"""Tests for scenesmith.change_detection.navmesh (need data/House; skipped otherwise)."""

import logging

from pathlib import Path

import numpy as np
import pytest

from scenesmith.change_detection.navmesh import build_navmesh
from scenesmith.change_detection.scene_inventory import load_scene_inventory

SCENE_047_DIR = Path(__file__).resolve().parents[2] / "data" / "House" / "scene_047"

pytestmark = pytest.mark.skipif(
    not SCENE_047_DIR.exists(),
    reason="Example scenes not found under data/House (see README)",
)


@pytest.fixture(scope="module")
def navmesh():
    inventory = load_scene_inventory(SCENE_047_DIR)
    return build_navmesh(SCENE_047_DIR, inventory)


def test_two_doorways_detected(navmesh):
    # scene_047 has 3 rooms (bedroom, hallway, walk_in_closet) connected by 2 interior doors.
    assert len(navmesh.doorways) == 2
    room_pairs = {frozenset((d.room_a, d.room_b)) for d in navmesh.doorways}
    assert frozenset(("bedroom", "hallway")) in room_pairs
    assert frozenset(("bedroom", "walk_in_closet")) in room_pairs


def test_single_connected_component(navmesh):
    assert len(navmesh.components()) == 1


def test_is_navigable_true_in_open_floor_area(navmesh):
    # A sampled walkable point is, by construction, navigable -- this is really a smoke test
    # that random_point()/is_navigable() agree with each other.
    rng = np.random.default_rng(5)
    p = navmesh.random_point(rng)
    assert navmesh.is_navigable(p)


def test_is_navigable_false_inside_furniture_footprint(navmesh):
    # bedroom_bed_0's world footprint (from scene_inventory) -- its center is deep inside the
    # bed, nowhere near a doorway or wall.
    inventory = load_scene_inventory(SCENE_047_DIR)
    bed = inventory.objects["bedroom_bed_0"]
    center = (bed.bbox_min_world[:2] + bed.bbox_max_world[:2]) / 2
    assert not navmesh.is_navigable(center)


def test_shortest_path_crosses_both_doorways(navmesh):
    rng = np.random.default_rng(1)
    closet_pts, hallway_pts = [], []
    for _ in range(3000):
        p = navmesh.random_point(rng)
        if p[1] < 2.0:
            closet_pts.append(p)
        elif p[1] > 7.0:
            hallway_pts.append(p)
        if closet_pts and hallway_pts:
            break
    assert closet_pts and hallway_pts

    path = navmesh.shortest_path(closet_pts[0], hallway_pts[0])
    assert len(path) > 1
    ys = [p[1] for p in path]
    # The two doorway world-Y positions (bedroom/hallway at y~6.7, bedroom/closet at y~2.4).
    doorway_ys = sorted(d.world_center[1] for d in navmesh.doorways)
    for door_y in doorway_ys:
        assert any(abs(y - door_y) < 0.3 for y in ys), (
            f"path never comes within 0.3m of doorway at y={door_y:.2f} -- "
            "suggests it's routing through a wall instead of the actual opening"
        )


def test_shortest_path_stays_on_walkable_grid(navmesh):
    rng = np.random.default_rng(2)
    a = navmesh.random_point(rng)
    b = navmesh.random_point(rng)
    path = navmesh.shortest_path(a, b)
    for point in path:
        assert navmesh.is_navigable(point)


def test_clearance_is_zero_outside_and_positive_inside(navmesh):
    inventory = load_scene_inventory(SCENE_047_DIR)
    bed = inventory.objects["bedroom_bed_0"]
    center = (bed.bbox_min_world[:2] + bed.bbox_max_world[:2]) / 2
    assert navmesh.clearance(center) == 0.0

    rng = np.random.default_rng(3)
    p = navmesh.random_point(rng)
    assert navmesh.clearance(p) > 0.0


def test_snap_is_idempotent_on_navigable_points(navmesh):
    rng = np.random.default_rng(4)
    p = navmesh.random_point(rng)
    snapped = navmesh.snap(p)
    np.testing.assert_allclose(snapped, p)


SCENE_206_DIR = Path(__file__).resolve().parents[2] / "data" / "House" / "scene_206"


@pytest.mark.skipif(not SCENE_206_DIR.exists(), reason="scene_206 not extracted locally")
def test_large_scene_single_connected_component():
    """scene_206 (13 rooms) must give one connected navmesh (small pockets are dropped)."""
    inventory = load_scene_inventory(SCENE_206_DIR, scene_id="scene_206")
    nav = build_navmesh(SCENE_206_DIR, inventory)
    assert len(nav.components()) == 1


SCENE_097_DIR = Path(__file__).resolve().parents[2] / "data" / "House" / "scene_097"


@pytest.mark.skipif(not SCENE_097_DIR.exists(), reason="scene_097 not extracted locally")
def test_scene_097_bedroom_pinch_point_stays_connected():
    """scene_097's bedroom furniture must not split the room into two pockets at the default robot width."""
    inventory = load_scene_inventory(SCENE_097_DIR, scene_id="scene_097")
    nav = build_navmesh(SCENE_097_DIR, inventory)
    assert len(nav.components()) == 1


DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "House"


@pytest.mark.parametrize(
    "scene_id,orphaned_room_ids",
    [
        ("scene_190", {"bedroom", "closet", "hallway", "living_room"}),
        ("scene_194", {"back_hall", "fitting_vestibule"}),
        ("scene_204", {"hallway"}),
    ],
)
def test_orphaned_room_geometry_is_skipped_not_a_crash(scene_id, orphaned_room_ids, caplog):
    """Room geometry with no frame in house.dmd.yaml must be skipped with a warning, not crash."""
    scene_dir = DATA_ROOT / scene_id
    if not scene_dir.exists():
        pytest.skip(f"{scene_id} not extracted locally")

    inventory = load_scene_inventory(scene_dir, scene_id=scene_id)
    with caplog.at_level(logging.WARNING):
        nav = build_navmesh(scene_dir, inventory)

    assert len(nav.components()) >= 1
    for room_id in orphaned_room_ids:
        assert any(room_id in rec.message for rec in caplog.records)
