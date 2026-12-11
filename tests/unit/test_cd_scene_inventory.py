"""Tests for scenesmith.change_detection.scene_inventory (need data/House; skipped otherwise)."""

from pathlib import Path

import numpy as np
import pytest

from scenesmith.change_detection.scene_inventory import (
    CATEGORIES,
    SUPPORTING_CATEGORIES,
    dump_support_tree,
    load_scene_inventory,
)

SCENE_047_DIR = Path(__file__).resolve().parents[2] / "data" / "House" / "scene_047"

pytestmark = pytest.mark.skipif(
    not SCENE_047_DIR.exists(),
    reason="Example scenes not found under data/House (see README)",
)


@pytest.fixture(scope="module")
def inventory():
    return load_scene_inventory(SCENE_047_DIR)


def test_object_count_matches_hand_computed_total(inventory):
    # 80 add_model directives - 3 room_geometry_* models (investigation doc's hand count).
    assert len(inventory.objects) == 77


def test_every_object_has_a_known_category(inventory):
    for obj in inventory.objects.values():
        assert obj.category in CATEGORIES


def test_no_cycles_in_support_dag(inventory):
    assert not inventory.has_cycle()


def test_wall_and_ceiling_mounted_objects_are_always_roots(inventory):
    for obj in inventory.objects.values():
        if obj.category not in SUPPORTING_CATEGORIES:
            assert obj.parent_id is None


def test_parentless_manipulands_are_legitimately_floor_level(inventory):
    """A parentless manipuland must rest on the floor (bottom Z ~ 0)."""
    floor_eps = 0.05
    for obj in inventory.objects.values():
        if obj.category == "manipuland" and obj.parent_id is None:
            assert obj.bbox_min_world[2] < floor_eps, (
                f"{obj.stable_id} has no parent and sits above floor level "
                f"(bottom_z={obj.bbox_min_world[2]:.3f}) -- the containment/shelf fallbacks "
                "should have resolved this."
            )


def test_bed_headboard_items_resolve_via_wall_shelf(inventory):
    """Items above scene_047's bed rest on a wall-mounted shelf, so wall-mounted objects must be
    parent candidates.
    """
    for stable_id in (
        "bedroom_bud_vase_0",
        "bedroom_framed_photo_0",
        "bedroom_potted_plant_0",
        "bedroom_hardcover_book_0_s1_0",
    ):
        assert inventory.objects[stable_id].parent_id == "bedroom_shelf_0"


def test_kept_manipuland_ancestor_chain_resolves_or_is_root(inventory):
    """Every manipuland's ancestor chain (if any) terminates at a root without error -- this is
    the actual invariant Step 4's sampling depends on (DAG roots ⊇ free-choice units)."""
    for obj in inventory.objects.values():
        if obj.category != "manipuland":
            continue
        chain = inventory.ancestors(obj.stable_id)
        # No duplicates (would indicate a cycle, already covered by test_no_cycles_in_support_dag,
        # but double-check the chain itself terminates in bounded steps).
        assert len(chain) == len(set(chain))
        assert len(chain) <= len(inventory.objects)


def test_support_tree_dump_is_stable_and_nonempty(inventory, tmp_path):
    text = dump_support_tree(inventory)
    assert text.strip()
    # Every object appears exactly once.
    for stable_id in inventory.objects:
        assert text.count(stable_id) == 1


def test_inventory_parse_is_deterministic():
    inv_a = load_scene_inventory(SCENE_047_DIR)
    inv_b = load_scene_inventory(SCENE_047_DIR)
    assert set(inv_a.objects) == set(inv_b.objects)
    for stable_id in inv_a.objects:
        a, b = inv_a.objects[stable_id], inv_b.objects[stable_id]
        assert a.parent_id == b.parent_id
        assert a.category == b.category


SCENE_197_DIR = Path(__file__).resolve().parents[2] / "data" / "House" / "scene_197"


@pytest.mark.skipif(not SCENE_197_DIR.exists(), reason="scene_197 not extracted locally")
def test_elevated_overlap_fallback_resolves_kitchen_worktable_items():
    """Pass 3 must parent scene_197's kitchen items to the worktables whose bbox top is a raised
    backsplash (passes 1 and 2 miss them).
    """
    inventory = load_scene_inventory(SCENE_197_DIR, scene_id="scene_197")
    expected_parents = {
        "kitchen_mixing_bowl_0": "kitchen_prep_table_0",
        "kitchen_squeeze_bottle_0": "kitchen_worktable_0",
        "kitchen_squeeze_bottle_1": "kitchen_worktable_0",
    }
    for stable_id, expected_parent in expected_parents.items():
        assert inventory.objects[stable_id].parent_id == expected_parent


@pytest.mark.skipif(not SCENE_197_DIR.exists(), reason="scene_197 not extracted locally")
def test_elevated_overlap_fallback_does_not_match_floor_standing_neighbors():
    """Pass 3 must not parent a floor-standing object (kitchen_fridge_0) to overlapping furniture."""
    inventory = load_scene_inventory(SCENE_197_DIR, scene_id="scene_197")
    fridge = inventory.objects["kitchen_fridge_0"]
    assert fridge.parent_id is None


SCENE_097_DIR = Path(__file__).resolve().parents[2] / "data" / "House" / "scene_097"


@pytest.mark.skipif(not SCENE_097_DIR.exists(), reason="scene_097 not extracted locally")
def test_multi_link_furniture_bbox_covers_the_whole_object():
    """Multi-link furniture (scene_097's nightstand and dresser) must get a bbox of the whole object."""
    inventory = load_scene_inventory(SCENE_097_DIR, scene_id="scene_097")

    nightstand = inventory.objects["bedroom_nightstand_0"]
    np.testing.assert_allclose(nightstand.bbox_min_world[2], 0.0, atol=0.01)
    assert (nightstand.bbox_max_world[1] - nightstand.bbox_min_world[1]) > 0.2  # real depth, not ~0.014m.

    dresser = inventory.objects["bedroom_dresser_0"]
    np.testing.assert_allclose(dresser.bbox_min_world[2], 0.0, atol=0.01)

    expected_parents = {
        "bedroom_hardcover_novel_0_s0_0": "bedroom_nightstand_0",
        "bedroom_reading_glasses_1": "bedroom_nightstand_0",
        "bedroom_jewelry_box_0": "bedroom_dresser_0",
        "bedroom_perfume_bottle_0": "bedroom_dresser_0",
    }
    for stable_id, expected_parent in expected_parents.items():
        assert inventory.objects[stable_id].parent_id == expected_parent
