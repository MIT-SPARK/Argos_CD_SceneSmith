"""Step 1: sample the object-removal states of each scene.

Writes `<output_root>/scenes-cd-states/<scene_id>/state_NN/house.dmd.yaml` and a `manifest.json`;
failures are logged to `logs/sample_states_errors_<timestamp>.log`.

Usage:
    python sample_states.py --scope house --all
    python sample_states.py --scope room --scene-id scene_047 --overwrite
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback

from datetime import datetime
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scenesmith.change_detection.config import CDConfig  # noqa: E402
from scenesmith.change_detection.sample_scene_states import (  # noqa: E402
    sample_states,
    write_manifest,
    write_state,
)
from scenesmith.change_detection.scene_inventory import load_scene_inventory  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Scenes are read from data/{House,Room} and outputs written to data/SceneSmith_CD_{House,Room}.
_SCOPE_DATA_DIRS = {
    "house": REPO_ROOT / "data" / "House",
    "room": REPO_ROOT / "data" / "Room",
}
_SCOPE_ROOTS = {
    "house": REPO_ROOT / "data" / "SceneSmith_CD_House",
    "room": REPO_ROOT / "data" / "SceneSmith_CD_Room",
}


def sample_states_for_scene(
    data_root: Path,
    states_root: Path,
    scene_id: str,
    config_path: Path | None,
    overwrite: bool,
) -> None:
    """Sample and write `states_root/<scene_id>/state_NN/house.dmd.yaml` (+ manifest) for one
    scene. Raises on failure -- the caller is responsible for catching/logging per-scene."""
    scene_dir = data_root / scene_id
    output_dir = states_root / scene_id
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists() and not overwrite:
        logger.info(
            f"Scene {scene_id}: manifest already exists at {manifest_path}, skipping "
            "(pass --overwrite to resample)."
        )
        return

    cfg = CDConfig.load(config_path)
    inventory = load_scene_inventory(scene_dir, scene_id=scene_id, config=cfg.inventory)
    states = sample_states(inventory, cfg.sampling)
    for state in states:
        write_state(scene_dir, inventory, state, output_dir)
    write_manifest(
        scene_id,
        states,
        cfg.sampling,
        output_dir,
        source_scene_path=scene_dir / "combined_house" / "house.dmd.yaml",
        num_objects_total=len(inventory.objects),
    )
    logger.info(f"Scene {scene_id}: sampled {len(states)} states -> {output_dir}")


def _resolve_scene_ids(args: argparse.Namespace) -> list[str]:
    if args.scene_id:
        return args.scene_id
    # --all: every subdirectory of data_root that actually looks like a house.
    return sorted(
        p.name
        for p in args.data_root.iterdir()
        if p.is_dir() and (p / "combined_house" / "house.dmd.yaml").exists()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument(
        "--scene-id", action="append", help="Process this scene (repeatable for multiple)."
    )
    scope.add_argument("--all", action="store_true", help="Process every scene under --data-root.")
    parser.add_argument(
        "--scope", choices=["house", "room"], default="house",
        help="Which scene scale to process -- selects default --data-root/--states-root "
        "(house: data/House + SceneSmith_CD_House; room: data/Room + SceneSmith_CD_Room). "
        "Ignored for any of those paths you pass explicitly.",
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--states-root", type=Path, default=None)
    parser.add_argument(
        "--config", type=Path, default=None, help="CDConfig YAML override (defaults to bundled config)."
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Resample even if this scene's manifest.json already exists.",
    )
    args = parser.parse_args()
    if args.data_root is None:
        args.data_root = _SCOPE_DATA_DIRS[args.scope]
    if args.states_root is None:
        args.states_root = _SCOPE_ROOTS[args.scope] / "scenes-cd-states"

    scene_ids = _resolve_scene_ids(args)
    logger.info(f"Sampling states for {len(scene_ids)} scene(s)")

    logs_dir = args.data_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    error_log_path = logs_dir / f"sample_states_errors_{timestamp}.log"

    failed: list[tuple[str, str]] = []
    for scene_id in scene_ids:
        try:
            sample_states_for_scene(args.data_root, args.states_root, scene_id, args.config, args.overwrite)
        except Exception:
            error = traceback.format_exc()
            logger.error(f"Scene {scene_id}: {error}, skipping.")
            failed.append((scene_id, error))
            with error_log_path.open("a") as f:
                f.write(f"{scene_id}\t{error}\n")

    if failed:
        logger.error(f"{len(failed)}/{len(scene_ids)} scene(s) failed: " + ", ".join(s for s, _ in failed))
        logger.error(f"Failed scene list at {error_log_path}")
    else:
        logger.info("All scenes completed without error.")


if __name__ == "__main__":
    main()
