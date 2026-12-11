"""Move rendered scene folders into the train/test split of `configs/scene_splits_<scope>.yaml`.

Re-runnable: scenes are found in whichever split folder they are in; scenes in no split (e.g.
failed renders) go to `--failed-dir-name`. Dry run unless `--execute` is given.

Usage:
    python move_scene_splits.py --scope room             # dry run
    python move_scene_splits.py --scope room --execute
"""

from __future__ import annotations

import argparse
import logging
import shutil

from pathlib import Path

import yaml

_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SCRIPT_DIR.parents[1]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Same convention as generate_trajectories.py / render_all_states.py / make_scene_splits.py.
_SCOPE_ROOTS = {
    "house": REPO_ROOT / "data" / "SceneSmith_CD_House",
    "room": REPO_ROOT / "data" / "SceneSmith_CD_Room",
}

# Non-split siblings of output_root that must never be treated as a split dir to scan into.
_NON_SPLIT_DIRS = {"scenes-cd-meta", "scenes-cd-states"}


def index_scenes_on_disk(output_root: Path, split_dir_names: set[str]) -> dict[str, Path]:
    """`{scene_id: path}` over the split folders under `output_root`; duplicates warn and keep the first."""
    index: dict[str, Path] = {}
    for split_dir_name in sorted(split_dir_names):
        split_dir = output_root / split_dir_name
        if not split_dir.is_dir():
            continue
        for scene_dir in sorted(split_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            if scene_dir.name in index:
                logger.warning(
                    f"Scene {scene_dir.name} found in both {index[scene_dir.name].parent.name} "
                    f"and {split_dir_name} -- keeping the former, leaving the latter untouched."
                )
                continue
            index[scene_dir.name] = scene_dir
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["house", "room"], default="house")
    parser.add_argument(
        "--output-root", type=Path, default=None,
        help="Root containing the split dirs. Default: --scope's SceneSmith_CD_* root.",
    )
    parser.add_argument(
        "--splits", type=Path, default=None,
        help="Split YAML (from make_scene_splits.py). Default: configs/scene_splits_<scope>.yaml "
        "next to this script.",
    )
    parser.add_argument(
        "--failed-dir-name", type=str, default="failed",
        help="Subdirectory unlisted (not-in-any-split) scene dirs are moved to.",
    )
    parser.add_argument(
        "--execute",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Actually perform the moves. Default is a dry run that only logs what would happen.",
    )
    args = parser.parse_args()

    output_root = args.output_root or _SCOPE_ROOTS[args.scope]
    splits_path = args.splits or (_SCRIPT_DIR / "configs" / f"scene_splits_{args.scope}.yaml")
    splits = yaml.safe_load(splits_path.read_text())

    # scene_id -> desired split name, from every key in the YAML (today: train/test).
    desired_split: dict[str, str] = {}
    for split_name, scene_ids in splits.items():
        for scene_id in scene_ids:
            desired_split[scene_id] = split_name

    split_dir_names = set(splits.keys()) | {args.failed_dir_name}
    index = index_scenes_on_disk(output_root, split_dir_names)

    prefix = "" if args.execute else "[dry-run] "
    moved = already_correct = missing = collisions = 0

    # Listed scenes: move to their assigned split (or leave alone if already correct).
    for scene_id, target_split in sorted(desired_split.items()):
        current_path = index.get(scene_id)
        if current_path is None:
            logger.warning(f"Scene {scene_id}: assigned to '{target_split}' but not found on disk anywhere.")
            missing += 1
            continue

        dest_path = output_root / target_split / scene_id
        if current_path == dest_path:
            already_correct += 1
            continue

        if dest_path.exists():
            logger.error(
                f"Scene {scene_id}: destination {dest_path} already exists and differs from "
                f"source {current_path} -- refusing to clobber, skipping."
            )
            collisions += 1
            continue

        logger.info(f"{prefix}{scene_id}: {current_path.parent.name} -> {target_split}")
        if args.execute:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(current_path), str(dest_path))
        moved += 1

    # Unlisted scenes: move to the failed dir so listed split dirs end up exactly matching the YAML.
    unlisted = 0
    for scene_id, current_path in sorted(index.items()):
        if scene_id in desired_split:
            continue
        dest_path = output_root / args.failed_dir_name / scene_id
        if current_path == dest_path:
            already_correct += 1
            continue

        if dest_path.exists():
            logger.error(
                f"Scene {scene_id}: destination {dest_path} already exists and differs from "
                f"source {current_path} -- refusing to clobber, skipping."
            )
            collisions += 1
            continue

        logger.info(f"{prefix}{scene_id}: {current_path.parent.name} -> {args.failed_dir_name} (unlisted)")
        if args.execute:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(current_path), str(dest_path))
        moved += 1
        unlisted += 1

    logger.info(
        f"{prefix}moved={moved} (unlisted->{args.failed_dir_name}: {unlisted}), "
        f"already_correct={already_correct}, missing={missing}, collisions={collisions}"
    )
    if not args.execute:
        logger.info("Dry run only -- pass --execute to perform these moves.")

    if collisions:
        raise SystemExit(f"{collisions} collision(s) -- resolve manually before re-running.")


if __name__ == "__main__":
    main()
