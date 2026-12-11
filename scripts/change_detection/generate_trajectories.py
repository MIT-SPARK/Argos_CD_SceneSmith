"""Step 2: build each scene's navmesh and, per state, a coverage plan and trajectory.

Writes `<output_root>/scenes-cd-meta/<scene_id>/`. States are re-sampled from the config (the
sampling is deterministic), so `--config` must match the one given to `sample_states.py`.
`--jobs` defaults to 1 because one renderer build can take 10-30+ GB.

Usage:
    python generate_trajectories.py --scope house --all
    python generate_trajectories.py --scope room --all --jobs 2
    python generate_trajectories.py --scene-id scene_047 --force-rebuild
    # Rebuild only the view-match caches from saved trajectories:
    python generate_trajectories.py --all --view-match-only
"""

from __future__ import annotations

import argparse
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
from scenesmith.change_detection.dataset_writer import build_scene_meta  # noqa: E402
from scenesmith.change_detection.navmesh import build_navmesh  # noqa: E402
from scenesmith.change_detection.sample_scene_states import sample_states  # noqa: E402
from scenesmith.change_detection.scene_inventory import load_scene_inventory  # noqa: E402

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


def generate_trajectories_for_scene(
    data_root: Path,
    states_root: Path,
    meta_root: Path,
    scene_id: str,
    config_path: Path | None,
    force_rebuild: bool,
    overwrite_view_match: bool = False,
    view_match_only: bool = False,
    process_index: int = 0,
) -> None:
    """Worker function for `run_scenes_parallel` -- MUST accept `process_index` (see
    `parallel_scenes.py`'s module docstring); unused here since this stage doesn't drive a tqdm
    bar of its own (build_scene_meta's per-state loop is fast enough not to need one)."""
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
    inventory = load_scene_inventory(scene_dir, scene_id=scene_id, config=cfg.inventory)
    navmesh = build_navmesh(scene_dir, inventory, config=cfg.navmesh)
    # Deterministic re-derivation, not a re-parse of objects_meta.json -- see module docstring.
    states = sample_states(inventory, cfg.sampling)

    meta_dir = build_scene_meta(
        scene_dir,
        states_dir,
        meta_root,
        cfg,
        navmesh,
        inventory,
        states,
        force_rebuild=force_rebuild,
        overwrite_view_match=overwrite_view_match,
        view_match_only=view_match_only,
    )
    logger.info(f"Scene {scene_id}: wrote scene meta -> {meta_dir}")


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
        "--meta-root (house: data/House + SceneSmith_CD_House; room: data/Room + "
        "SceneSmith_CD_Room). Ignored for any of those paths you pass explicitly.",
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--states-root", type=Path, default=None)
    parser.add_argument("--meta-root", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None, help="CDConfig YAML override.")
    parser.add_argument(
        "--force-rebuild",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Recompute coverage plans/trajectories even if already persisted (see build_scene_meta).",
    )
    parser.add_argument(
        "--overwrite-view-match",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Rebuild view-match caches even if already present. Implied automatically "
        "whenever any trajectory in the scene was itself rebuilt this run.",
    )
    parser.add_argument(
        "--view-match-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Rebuild ONLY the view-match caches from trajectories already persisted on disk "
        "-- never builds a trajectory renderer, never rewrites the manifest or config.yaml "
        "sidecar. A state with no persisted trajectory is warned about and skipped. Use after "
        "editing the config's view_match section. Mutually exclusive with --force-rebuild.",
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
    if args.view_match_only and args.force_rebuild:
        parser.error("--view-match-only and --force-rebuild are mutually exclusive.")
    if args.data_root is None:
        args.data_root = _SCOPE_DATA_DIRS[args.scope]
    if args.meta_root is None:
        args.meta_root = _SCOPE_ROOTS[args.scope]
    if args.states_root is None:
        args.states_root = _SCOPE_ROOTS[args.scope] / "scenes-cd-states"

    scene_ids = _resolve_scene_ids(args)
    logger.info(f"Generating trajectories for {len(scene_ids)} scene(s), jobs={args.jobs}")

    logs_dir = args.data_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    error_log_path = logs_dir / f"generate_trajectories_errors_{timestamp}.log"

    memory_limit_gb = args.memory_limit_gb if args.memory_limit_gb > 0 else None

    def args_for_scene(scene_id: str) -> tuple:
        return (
            args.data_root,
            args.states_root,
            args.meta_root,
            scene_id,
            args.config,
            args.force_rebuild,
            args.overwrite_view_match,
            args.view_match_only,
        )

    failed_scenes = run_scenes_parallel(
        scene_ids,
        generate_trajectories_for_scene,
        args_for_scene,
        args.jobs,
        error_log_path,
        logger,
        desc="Generating trajectories",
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
