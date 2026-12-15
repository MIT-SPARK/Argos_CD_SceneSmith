"""Tests for scenesmith.change_detection.sample_scene_states (need data/House; skipped otherwise)."""

from pathlib import Path

import pytest

from scenesmith.change_detection.config import SamplingConfig
from scenesmith.change_detection.sample_scene_states import (
    emit_filtered_dmd,
    pairwise_jaccard_distances,
    sample_states,
    write_manifest,
    write_state,
)
from scenesmith.change_detection.scene_inventory import load_scene_inventory

SCENE_047_DIR = Path(__file__).resolve().parents[2] / "data" / "House" / "scene_047"

pytestmark = pytest.mark.skipif(
    not SCENE_047_DIR.exists(),
    reason="Example scenes not found under data/House (see README)",
)


@pytest.fixture(scope="module")
def inventory():
    return load_scene_inventory(SCENE_047_DIR)


@pytest.fixture
def config():
    return SamplingConfig()


def test_sampling_is_byte_identical_across_two_runs(inventory, config):
    states_a = sample_states(inventory, config)
    states_b = sample_states(inventory, config)
    assert [s.kept_ids for s in states_a] == [s.kept_ids for s in states_b]
    assert [s.removed_ids for s in states_a] == [s.removed_ids for s in states_b]


def test_pairwise_jaccard_distance_meets_threshold(inventory, config):
    states = sample_states(inventory, config)
    for _, _, distance in pairwise_jaccard_distances(states):
        assert distance >= config.min_pairwise_diff


def test_no_orphaned_manipuland_in_any_state(inventory, config):
    """Every kept manipuland's DAG ancestor chain must also be kept -- this is automatic by
    construction (whole subtrees are kept/removed together), but verify it holds regardless."""
    states = sample_states(inventory, config)
    for state in states:
        for stable_id in state.kept_ids:
            for ancestor in inventory.ancestors(stable_id):
                assert ancestor in state.kept_ids, (
                    f"state {state.state_index}: {stable_id} kept but ancestor "
                    f"{ancestor} removed"
                )


def test_manipuland_can_vary_independently_of_a_kept_structural_parent(inventory, config):
    """A manipuland must be able to differ between states whose furniture parent is kept in both."""
    states = sample_states(inventory, config)
    kept_sets = [s.kept_ids for s in states]

    found = False
    for stable_id, obj in inventory.objects.items():
        if obj.category != "furniture":
            continue
        kept_in = [i for i, ks in enumerate(kept_sets) if stable_id in ks]
        if len(kept_in) < 2:
            continue
        manip_children = [c for c in inventory.children(stable_id) if inventory.objects[c].category == "manipuland"]
        if not manip_children:
            continue
        child_sets = {frozenset(c for c in manip_children if c in kept_sets[i]) for i in kept_in}
        if len(child_sets) > 1:
            found = True
            break

    assert found, (
        "No furniture item was found kept across >=2 states with differing manipuland "
        "children -- either the sampler regressed to root-only variation, or this scene/seed "
        "combination just didn't produce one by chance (rerun with a different seed to check "
        "before assuming a regression)."
    )


def test_num_states_matches_config(inventory, config):
    states = sample_states(inventory, config)
    assert len(states) == config.num_states


def test_kept_and_removed_partition_all_objects(inventory, config):
    states = sample_states(inventory, config)
    all_ids = set(inventory.objects.keys())
    for state in states:
        assert state.kept_ids | state.removed_ids == all_ids
        assert state.kept_ids & state.removed_ids == set()


def test_unreachable_diversity_threshold_raises(inventory):
    """An impossible min_pairwise_diff (e.g. 1.0, requiring fully disjoint kept-sets across
    3 states, which can't happen when most objects are always-kept-together via DAG roots)
    should raise rather than silently accept an insufficiently diverse state."""
    impossible_config = SamplingConfig(min_pairwise_diff=1.0, max_resample_attempts=5)
    with pytest.raises(RuntimeError, match="Could not sample state"):
        sample_states(inventory, impossible_config)


def test_emit_filtered_dmd_drops_removed_object_directives(inventory, config):
    states = sample_states(inventory, config)
    state = states[0]
    source_dmd = SCENE_047_DIR / "combined_house" / "house_furniture_welded.dmd.yaml"
    filtered = emit_filtered_dmd(source_dmd, state.removed_ids)

    for removed_id in state.removed_ids:
        assert f"name: {removed_id}" not in filtered and f"name: '{removed_id}'" not in filtered
    for kept_id in state.kept_ids:
        assert kept_id in filtered  # Appears somewhere (add_model name or add_weld child).


def test_emit_filtered_dmd_preserves_room_geometry(inventory, config):
    states = sample_states(inventory, config)
    source_dmd = SCENE_047_DIR / "combined_house" / "house_furniture_welded.dmd.yaml"
    filtered = emit_filtered_dmd(source_dmd, states[0].removed_ids)
    for room_id in {obj.room_id for obj in inventory.objects.values()}:
        assert f"room_geometry_{room_id}" in filtered


def test_filtered_dmd_loads_in_drake(inventory, config, tmp_path):
    from scenesmith.agent_utils.drake_utils import create_plant_from_dmd

    states = sample_states(inventory, config)
    state = states[0]
    write_state(SCENE_047_DIR, inventory, state, tmp_path)

    dmd_path = tmp_path / f"state_{state.state_index:02d}" / "house.dmd.yaml"
    builder, plant, scene_graph = create_plant_from_dmd(dmd_path, SCENE_047_DIR)
    # +3 for the always-kept room_geometry models; +1 for world.
    assert plant.num_model_instances() >= len(state.kept_ids)


def test_write_state_and_manifest_round_trip(inventory, config, tmp_path):
    import json

    states = sample_states(inventory, config)
    for state in states:
        write_state(SCENE_047_DIR, inventory, state, tmp_path)
    write_manifest(inventory.scene_id, states, config, tmp_path)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["scene_id"] == inventory.scene_id
    assert len(manifest["states"]) == config.num_states

    for state in states:
        state_dir = tmp_path / f"state_{state.state_index:02d}"
        assert (state_dir / "house.dmd.yaml").exists()
        meta_path = state_dir / f"state_{state.state_index:02d}.objects_meta.json"
        meta = json.loads(meta_path.read_text())
        assert len(meta) == len(state.kept_ids)
        assert {o["stable_id"] for o in meta} == state.kept_ids
        prefix = f"{SCENE_047_DIR.parent.name}/{SCENE_047_DIR.name}/"
        assert all(o["asset_path"].startswith(prefix) for o in meta)
