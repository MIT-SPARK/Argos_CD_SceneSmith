"""Step 3: render every state pair of each scene into `<output_root>/train/<scene_id>/`.

States are read back from what `sample_states.py` wrote, and trajectories from
`scenes-cd-meta/`. Each state's RGB is rendered once and reused by all its pairs; masks are
rendered per pair (both directions in one call). By default only one renderer is alive at a
time; `--reuse-renderer-across-pairs` keeps renderers between pairs (faster, about twice the
peak memory). Scenes are split into train/test afterwards (make/move_scene_splits.py).

Usage:
    python render_all_states.py --scope house --all
    python render_all_states.py --scope room --all --jobs 2
    python render_all_states.py --scene-id scene_047 --overwrite
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from datetime import datetime
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(_SCRIPT_DIR))  # for parallel_scenes (scripts/ has no __init__.py)

from parallel_scenes import run_scenes_parallel  # noqa: E402

from scenesmith.change_detection.config import CDConfig  # noqa: E402
from scenesmith.change_detection.dataset_writer import load_trajectory  # noqa: E402
from scenesmith.change_detection.render_change_masks import (  # noqa: E402
    RendererCache,
    render_change_masks_for_pair,
)
from scenesmith.change_detection.sample_scene_states import SceneState  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# House and room scenes use separate input and output roots (see sample_states.py).
_SCOPE_DATA_DIRS = {
    "house": REPO_ROOT / "data" / "House",
    "room": REPO_ROOT / "data" / "Room",
}
_SCOPE_ROOTS = {
    "house": REPO_ROOT / "data" / "SceneSmith_CD_House",
    "room": REPO_ROOT / "data" / "SceneSmith_CD_Room",
}
DEFAULT_MEMORY_LIMIT_GB = 95.0

# Everything renders into train/; move_scene_splits.py assigns the test split afterwards.
DEFAULT_SPLIT = "train"


def _load_states_from_disk(states_dir: Path) -> list[SceneState]:
    """States from `manifest.json` and each `state_NN.objects_meta.json` (`removed_ids` is left
    empty; only `state_index` and `kept_ids` are used).
    """
    manifest = json.loads((states_dir / "manifest.json").read_text())
    states = []
    for state_entry in manifest["states"]:
        state_index = state_entry["state_index"]
        objects_meta_path = (
            states_dir / f"state_{state_index:02d}" / f"state_{state_index:02d}.objects_meta.json"
        )
        objects_meta = json.loads(objects_meta_path.read_text())
        kept_ids = frozenset(obj["stable_id"] for obj in objects_meta)
        states.append(SceneState(state_index=state_index, kept_ids=kept_ids, removed_ids=frozenset()))
    return sorted(states, key=lambda s: s.state_index)


def render_all_states_for_scene(
    data_root: Path,
    states_root: Path,
    meta_root: Path,
    output_root: Path,
    scene_id: str,
    config_path: Path | None,
    overwrite: bool,
    split: str,
    reuse_renderer_across_pairs: bool = False,
    process_index: int = 0,
) -> None:
    """Worker function for `run_scenes_parallel` -- MUST accept `process_index`."""
    scene_dir = data_root / scene_id
    states_dir = states_root / scene_id
    manifest_path = states_dir / "manifest.json"
    if not manifest_path.exists():
        logger.warning(
            f"Scene {scene_id}: no states manifest at {manifest_path} -- run sample_states.py "
            "for this scene first. Skipping."
        )
        return

    cfg = CDConfig.load(config_path)
    states = _load_states_from_disk(states_dir)

    trajectories = {
        state.state_index: load_trajectory(meta_root, scene_id, state.state_index)
        for state in states
    }

    output_dir = output_root / split / scene_id
    output_manifest_path = output_dir / "manifest.json"
    existing_manifest = (
        json.loads(output_manifest_path.read_text()) if output_manifest_path.exists() else {"pairs": {}}
    )

    all_pairs = [(i, j) for i in range(len(states)) for j in range(i + 1, len(states))]
    pairs_to_render = [
        (i, j)
        for i, j in all_pairs
        if overwrite
        or f"{states[i].state_index}_vs_{states[j].state_index}" not in existing_manifest.get("pairs", {})
    ]
    if not pairs_to_render:
        logger.info(f"Scene {scene_id}: all {len(all_pairs)} pair(s) already rendered, skipping.")
        return

    render_resolution = cfg.camera.render_resolution

    # Default: no shared renderer cache, so at most one renderer is alive. Each state's RGB is
    # rendered once and reused by its other pairs (state_render_cache).
    state_render_cache: dict = {}

    cache: RendererCache | None = None
    if reuse_renderer_across_pairs:
        # Opt-in: one shared RendererCache per scene, one reservation per state.
        cache = RendererCache()
        touched_state_indices = {states[idx].state_index for pair in pairs_to_render for idx in pair}
        for state_index in touched_state_indices:
            dmd_path = states_dir / f"state_{state_index:02d}" / "house.dmd.yaml"
            key = (str(dmd_path), render_resolution)
            cache.reserve(key, count=1)

    try:
        for i, j in pairs_to_render:
            state_a, state_b = states[i], states[j]
            render_change_masks_for_pair(
                scene_id=scene_id,
                scene_dir=scene_dir,
                states_dir=states_dir,
                state_a=state_a,
                state_b=state_b,
                trajectory_a=trajectories[state_a.state_index],
                trajectory_b=trajectories[state_b.state_index],
                render_resolution=render_resolution,
                output_dir=output_dir,
                config=cfg.dataset,
                renderer_cache=cache,
                state_render_cache=state_render_cache,
            )
            logger.info(
                f"Scene {scene_id}: rendered pair {state_a.state_index}_vs_{state_b.state_index}"
            )
    finally:
        if cache is not None:
            cache.close_all()

    logger.info(f"Scene {scene_id}: {len(pairs_to_render)}/{len(all_pairs)} pair(s) rendered -> {output_dir}")


def _resolve_scene_ids(args: argparse.Namespace) -> list[str]:
    if args.scene_id:
        return args.scene_id
    return sorted(
        p.name
        for p in args.states_root.iterdir()
        if p.is_dir() and (p / "manifest.json").exists()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument(
        "--scene-id", action="append", help="Process this scene (repeatable for multiple)."
    )
    scope.add_argument(
        "--all", action="store_true", help="Process every scene with a states manifest under --states-root."
    )
    parser.add_argument(
        "--scope", choices=["house", "room"], default="house",
        help="Which scene scale to process -- selects default --data-root/--states-root/"
        "--meta-root/--output-root (house: data/House + SceneSmith_CD_House; room: data/Room + "
        "SceneSmith_CD_Room). Ignored for any of those paths you pass explicitly.",
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--states-root", type=Path, default=None)
    parser.add_argument("--meta-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--split", type=str, default=DEFAULT_SPLIT)
    parser.add_argument("--config", type=Path, default=None, help="CDConfig YAML override.")
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Re-render pairs that already have a manifest.json entry.",
    )
    parser.add_argument(
        "--reuse-renderer-across-pairs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Share one RendererCache per scene so a state used in 2+ pairs is only built once "
        "(faster) instead of once per pair (default, safer). Costs up to ~2x peak memory -- see "
        "module docstring; only use this for scenes you know are small enough to afford it.",
    )
    parser.add_argument(
        "--jobs", "-j", type=int, default=1,
        help="Scenes to process concurrently, each in its own subprocess. Default 1 -- a single "
        "scene's renderer build has been measured at 10-30+ GB RSS, see trajectory_renderer.py.",
    )
    parser.add_argument(
        "--memory-limit-gb", type=float, default=DEFAULT_MEMORY_LIMIT_GB,
        help="Kill+skip a scene whose worker process's RSS exceeds this (GB). Set to a large "
        "number or a negative value to effectively disable.",
    )
    args = parser.parse_args()
    if args.data_root is None:
        args.data_root = _SCOPE_DATA_DIRS[args.scope]
    if args.meta_root is None:
        args.meta_root = _SCOPE_ROOTS[args.scope]
    if args.states_root is None:
        args.states_root = _SCOPE_ROOTS[args.scope] / "scenes-cd-states"
    if args.output_root is None:
        args.output_root = _SCOPE_ROOTS[args.scope] 

    scene_ids = _resolve_scene_ids(args)
    logger.info(f"Rendering change masks for {len(scene_ids)} scene(s), jobs={args.jobs}")

    logs_dir = args.data_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    error_log_path = logs_dir / f"render_all_states_errors_{timestamp}.log"

    memory_limit_gb = args.memory_limit_gb if args.memory_limit_gb > 0 else None

    def args_for_scene(scene_id: str) -> tuple:
        return (
            args.data_root, args.states_root, args.meta_root, args.output_root, scene_id,
            args.config, args.overwrite, args.split, args.reuse_renderer_across_pairs,
        )

    failed_scenes = run_scenes_parallel(
        scene_ids,
        render_all_states_for_scene,
        args_for_scene,
        args.jobs,
        error_log_path,
        logger,
        desc="Rendering change masks",
        memory_limit_gb=memory_limit_gb,
    )

    if failed_scenes:
        logger.error(
            f"{len(failed_scenes)}/{len(scene_ids)} scene(s) failed: "
            + ", ".join(s for s, _ in failed_scenes)
        )
        logger.error(f"Failed scene list at {error_log_path}")
    else:
        logger.info("All scenes completed without error.")


if __name__ == "__main__":
    main()
