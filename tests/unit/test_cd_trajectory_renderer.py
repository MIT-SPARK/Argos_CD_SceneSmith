"""Tests for scenesmith.change_detection.trajectory_renderer (need data/House; skipped otherwise)."""

from pathlib import Path

import numpy as np
import pytest

from scenesmith.change_detection.scene_inventory import load_scene_inventory
from scenesmith.change_detection.trajectory_renderer import (
    LabelMapEntry,
    RendererCache,
    build_trajectory_renderer,
    compute_change_mask,
    look_at,
)

SCENE_047_DIR = Path(__file__).resolve().parents[2] / "data" / "House" / "scene_047"

pytestmark = pytest.mark.skipif(
    not SCENE_047_DIR.exists(),
    reason="Example scenes not found under data/House (see README)",
)


@pytest.fixture(scope="module")
def renderer():
    dmd_path = SCENE_047_DIR / "combined_house" / "house.dmd.yaml"
    return build_trajectory_renderer(dmd_path, SCENE_047_DIR, width=128, height=128)


@pytest.fixture(scope="module")
def inventory():
    return load_scene_inventory(SCENE_047_DIR)


# Three hand-picked poses spanning different rooms/viewing angles.
_TEST_POSES = [
    look_at([1.8, 8.0, 1.5], [1.8, 6.9, 1.5]),  # Hallway looking toward bedroom doorway.
    look_at([1.0, 3.0, 1.5], [2.8, 6.2, 1.5]),  # Bedroom, diagonal across the room.
    look_at([1.8, 1.0, 1.5], [1.8, 2.2, 1.5]),  # Walk-in closet.
]


@pytest.mark.parametrize("pose", _TEST_POSES)
def test_render_produces_consistent_nondegenerate_images(renderer, pose):
    frames = renderer.render(pose)
    assert frames.color.shape == (128, 128, 4)
    assert frames.depth.shape == (128, 128)
    assert frames.label.shape == (128, 128)

    finite_depth = frames.depth[np.isfinite(frames.depth)]
    assert finite_depth.size > 0
    assert finite_depth.min() < finite_depth.max()  # Not a flat/degenerate depth field.

    assert len(np.unique(frames.label)) > 1  # More than just background.


def test_label_map_covers_every_inventory_object(renderer, inventory):
    labeled_model_instances = {entry.model_instance_name for entry in renderer.label_map.values()}
    missing = set(inventory.objects.keys()) - labeled_model_instances
    assert not missing, f"Inventory objects with no entry in the label map: {missing}"


def test_label_map_has_no_duplicate_render_labels(renderer):
    render_labels = [entry.render_label for entry in renderer.label_map.values()]
    assert len(render_labels) == len(set(render_labels))


def test_render_is_deterministic_for_a_fixed_pose(renderer):
    pose = _TEST_POSES[0]
    frames_a = renderer.render(pose)
    frames_b = renderer.render(pose)
    np.testing.assert_array_equal(frames_a.color, frames_b.color)
    np.testing.assert_array_equal(frames_a.label, frames_b.label)


def test_reused_diagram_is_fast_per_frame(renderer):
    """The whole point of building once: repeated renders on the same diagram should be fast
    enough for a ~1000-frame trajectory (Step 6) to be feasible -- budget a generous per-frame
    ceiling well above what was measured (~12ms/frame) to avoid a flaky test on a loaded CI box."""
    import time

    poses = [look_at([1.8 + 0.01 * i, 8.0 - 0.01 * i, 1.5], [1.8, 6.9, 1.5]) for i in range(10)]
    start = time.perf_counter()
    for pose in poses:
        renderer.render(pose)
    elapsed = time.perf_counter() - start
    ms_per_frame = elapsed / len(poses) * 1000.0
    assert ms_per_frame < 500.0, f"{ms_per_frame:.1f} ms/frame -- too slow for a 1000-frame trajectory"


def test_look_at_produces_valid_rotation():
    pose = look_at([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    R = pose.rotation().matrix()
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-9)


def test_look_at_handles_straight_up_target():
    # world_up parallel to view direction -- must not divide by zero / return NaN.
    pose = look_at([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    assert np.all(np.isfinite(pose.rotation().matrix()))


# --- compute_change_mask / RendererCache: post-hoc masks let one renderer serve many pairs ---


def _label_map(*names: str) -> dict[int, LabelMapEntry]:
    return {i: LabelMapEntry(render_label=i, model_instance_name=name) for i, name in enumerate(names)}


def test_compute_change_mask_marks_only_changed_geometry_pixels():
    label_map = _label_map("kept_a", "changed_b", "kept_c")
    label_image = np.array([[0, 1], [2, 1]], dtype=np.int32)  # label ids per pixel
    mask = compute_change_mask(label_image, label_map, changed_stable_ids={"changed_b"})
    np.testing.assert_array_equal(mask, np.array([[0, 255], [0, 255]], dtype=np.uint8))


def test_compute_change_mask_all_zero_when_no_changed_ids():
    label_map = _label_map("kept_a", "kept_b")
    label_image = np.array([[0, 1]], dtype=np.int32)
    mask = compute_change_mask(label_image, label_map, changed_stable_ids=set())
    assert mask.sum() == 0


def test_compute_change_mask_all_zero_when_changed_id_never_in_frame():
    label_map = _label_map("kept_a", "kept_b")
    label_image = np.array([[0, 1]], dtype=np.int32)
    mask = compute_change_mask(label_image, label_map, changed_stable_ids={"not_in_this_scene"})
    assert mask.sum() == 0


def test_renderer_cache_builds_once_and_reuses_across_get_calls():
    build_count = 0

    class _FakeRenderer:
        def close(self):
            pass

    def _fake_build():
        nonlocal build_count
        build_count += 1
        return _FakeRenderer()  # stand-in; this test only checks build_fn call count.

    cache = RendererCache()
    key = ("scene_047/state_00", (64, 64))
    cache.reserve(key, count=2)  # this state will be used by 2 pairs.
    first = cache.get_or_build(key, _fake_build)
    cache.release(key)
    second = cache.get_or_build(key, _fake_build)
    cache.release(key)

    assert build_count == 1, "second get_or_build call should reuse, not rebuild"
    assert first is second


def test_renderer_cache_closes_after_last_release():
    closed = []

    class _FakeRenderer:
        def close(self):
            closed.append(True)

    cache = RendererCache()
    key = ("scene_047/state_00", (64, 64))
    cache.reserve(key, count=2)
    cache.get_or_build(key, _FakeRenderer)
    cache.release(key)
    assert closed == [], "must not close while a reserved use is still pending"
    cache.release(key)
    assert closed == [True], "must close once the last reserved use releases"


def test_renderer_cache_default_single_use_closes_immediately():
    """No reserve() call (matches render_state_side's own-cache default path): a single
    get_or_build + release should close right away."""
    closed = []

    class _FakeRenderer:
        def close(self):
            closed.append(True)

    cache = RendererCache()
    key = ("scene_047/state_00", (64, 64))
    cache.get_or_build(key, _FakeRenderer)
    cache.release(key)
    assert closed == [True]
