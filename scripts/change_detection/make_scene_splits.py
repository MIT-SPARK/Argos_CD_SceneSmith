"""Randomly assign rendered scenes to train/test and write `configs/scene_splits_<scope>.yaml`.

Only scenes with a non-empty `manifest.json` (fully rendered) are assigned. This only writes
the YAML; move_scene_splits.py moves the folders. The released splits are already in configs/.

Usage:
    python make_scene_splits.py --scope room --test-frac 0.15 --seed 0
"""

from __future__ import annotations

import argparse
import json
import logging
import random

from pathlib import Path

import yaml

_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SCRIPT_DIR.parents[1]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Same convention as generate_trajectories.py / render_all_states.py.
_SCOPE_ROOTS = {
    "house": REPO_ROOT / "data" / "SceneSmith_CD_House",
    "room": REPO_ROOT / "data" / "SceneSmith_CD_Room",
}


def find_successful_scenes(split_dir: Path) -> list[str]:
    """Scene ids under `split_dir` with a `manifest.json` recording at least one rendered pair.
    Sorted for a deterministic input order to the RNG below."""
    scene_ids = []
    for scene_dir in sorted(split_dir.iterdir()):
        if not scene_dir.is_dir():
            continue
        manifest_path = scene_dir / "manifest.json"
        if not manifest_path.exists():
            logger.warning(f"Scene {scene_dir.name}: no manifest.json -- treating as failed, skipping.")
            continue
        manifest = json.loads(manifest_path.read_text())
        if not manifest.get("pairs"):
            logger.warning(f"Scene {scene_dir.name}: manifest.json has no pairs -- skipping.")
            continue
        scene_ids.append(scene_dir.name)
    return scene_ids


def make_splits(scene_ids: list[str], test_frac: float, seed: int) -> dict[str, list[str]]:
    """Randomly assign `scene_ids` into train/test, `round(len * test_frac)` of them to test."""
    shuffled = list(scene_ids)
    random.Random(seed).shuffle(shuffled)
    num_test = round(len(shuffled) * test_frac)
    test_ids, train_ids = shuffled[:num_test], shuffled[num_test:]
    return {"train": sorted(train_ids), "test": sorted(test_ids)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["house", "room"], default="house")
    parser.add_argument(
        "--output-root", type=Path, default=None,
        help="Root containing --split-name's scene folders. Default: --scope's SceneSmith_CD_* root.",
    )
    parser.add_argument(
        "--split-name", type=str, default="train",
        help="Subdirectory of --output-root holding every currently-generated scene, to be "
        "partitioned into the new train/test split (default: 'train', since that's where "
        "render_all_states.py currently writes everything -- see its DEFAULT_SPLIT comment).",
    )
    parser.add_argument("--test-frac", type=float, default=0.15, help="Fraction assigned to test.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Where to write the split YAML. Default: configs/scene_splits_<scope>.yaml next to "
        "this script.",
    )
    args = parser.parse_args()

    output_root = args.output_root or _SCOPE_ROOTS[args.scope]
    split_dir = output_root / args.split_name
    output_path = args.output or (_SCRIPT_DIR / "configs" / f"scene_splits_{args.scope}.yaml")

    scene_ids = find_successful_scenes(split_dir)
    if not scene_ids:
        raise SystemExit(f"No successfully-generated scenes found under {split_dir}.")

    splits = make_splits(scene_ids, args.test_frac, args.seed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(splits, sort_keys=False))

    logger.info(
        f"{len(scene_ids)} successful scene(s) under {split_dir} -> "
        f"{len(splits['train'])} train / {len(splits['test'])} test (seed={args.seed}) -> {output_path}"
    )


if __name__ == "__main__":
    main()
