"""Sample object-removal states of a scene (3 per scene) and write them as dmd.yaml files.

There is no in-memory scene model to re-export, so a state is written by filtering the
scene's `house_furniture_welded.dmd.yaml` as text: a removed object's `add_model` and its
`add_weld` blocks are dropped and everything else, including the `!AngleAxis` tags, is copied
byte for byte.
"""

from __future__ import annotations

import dataclasses as dc
import json
import os
import random
import re

from pathlib import Path

from scenesmith.change_detection.config import SamplingConfig
from scenesmith.change_detection.scene_inventory import SceneInventory

_DIRECTIVE_NAME_RE = re.compile(r"\bname:\s*'?([A-Za-z0-9_]+)'?")
_DIRECTIVE_CHILD_RE = re.compile(r"\bchild:\s*'?([A-Za-z0-9_]+)::")


@dc.dataclass
class SceneState:
    """One sampled object-removal state."""

    state_index: int
    kept_ids: frozenset[str]
    removed_ids: frozenset[str]


def sample_states(inventory: SceneInventory, config: SamplingConfig) -> list[SceneState]:
    """Sample `config.num_states` object-removal states of one scene.

    Top-down over the support DAG (`_sample_node`): roots and manipulands (at any depth) each roll
    `keep_ratio`; other objects follow their parent; a removed object removes its whole subtree.
    States are resampled (up to `max_resample_attempts`) until their Jaccard distance to every
    accepted state is at least `min_pairwise_diff`.

    Returns:
        The states; deterministic for a given (seed, scene_id).

    Raises:
        RuntimeError: If the diversity threshold cannot be met.
    """
    rng = random.Random(f"{config.seed}:{inventory.scene_id}")
    roots = sorted(inventory.roots())  # Sorted for determinism independent of dict insertion order.

    states: list[SceneState] = []
    for state_index in range(config.num_states):
        accepted: SceneState | None = None
        for _attempt in range(config.max_resample_attempts):
            decision: dict[str, bool] = {}
            for root in roots:
                _sample_node(root, is_root=True, parent_kept=True, rng=rng, config=config, inventory=inventory, decision=decision)
            kept_ids = {stable_id for stable_id, kept in decision.items() if kept}
            removed_ids = set(inventory.objects.keys()) - kept_ids

            candidate = SceneState(
                state_index=state_index,
                kept_ids=frozenset(kept_ids),
                removed_ids=frozenset(removed_ids),
            )
            if all(
                _jaccard_distance(candidate.kept_ids, other.kept_ids) >= config.min_pairwise_diff
                for other in states
            ):
                accepted = candidate
                break

        if accepted is None:
            raise RuntimeError(
                f"Could not sample state {state_index} for scene '{inventory.scene_id}' meeting "
                f"min_pairwise_diff={config.min_pairwise_diff} within "
                f"{config.max_resample_attempts} attempts against {len(states)} prior state(s)."
            )
        states.append(accepted)

    return states


def _sample_node(
    stable_id: str,
    is_root: bool,
    parent_kept: bool,
    rng: random.Random,
    config: SamplingConfig,
    inventory: SceneInventory,
    decision: dict[str, bool],
) -> None:
    """Keep/remove one DAG node into `decision`, then recurse into its children (sorted).

    - parent removed -> removed;
    - manipuland (any depth) or root -> own `keep_ratio` roll;
    - other furniture/wall/ceiling objects -> same as the parent.
    """
    obj = inventory.objects[stable_id]
    if not parent_kept:
        kept = False
    elif obj.category == "manipuland":
        kept = rng.random() < config.keep_ratio
    elif is_root:
        kept = rng.random() < config.keep_ratio
    else:
        kept = True

    decision[stable_id] = kept
    for child in sorted(inventory.children(stable_id)):
        _sample_node(
            child, is_root=False, parent_kept=kept, rng=rng, config=config, inventory=inventory, decision=decision
        )


def _jaccard_distance(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    intersection = a & b
    return 1.0 - len(intersection) / len(union)


def pairwise_jaccard_distances(states: list[SceneState]) -> list[tuple[int, int, float]]:
    """(state_i, state_j, distance) for every pair -- a debug/verification helper."""
    out = []
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            out.append((i, j, _jaccard_distance(states[i].kept_ids, states[j].kept_ids)))
    return out


def _split_top_level_directives(dmd_text: str) -> tuple[str, list[str]]:
    """Split a dmd.yaml into (header, [directive block, ...]); a block is a top-level "- " line
    plus its more-indented continuation lines.
    """
    lines = dmd_text.splitlines(keepends=True)
    header_lines: list[str] = []
    blocks: list[list[str]] = []
    for line in lines:
        if line.startswith("- "):
            blocks.append([line])
        elif blocks:
            blocks[-1].append(line)
        else:
            header_lines.append(line)
    return "".join(header_lines), ["".join(block) for block in blocks]


def _directive_references_removed_object(block: str, removed_ids: frozenset[str]) -> bool:
    """True if this directive block is an add_model/add_weld for a removed object."""
    name_match = _DIRECTIVE_NAME_RE.search(block)
    if name_match and name_match.group(1) in removed_ids:
        return True
    child_match = _DIRECTIVE_CHILD_RE.search(block)
    if child_match and child_match.group(1) in removed_ids:
        return True
    return False


def emit_filtered_dmd(source_dmd_path: Path, removed_ids: frozenset[str]) -> str:
    """Filter `source_dmd_path`'s directives, dropping every add_model/add_weld block for a
    removed object. Room frames/geometry and every other directive pass through byte-for-byte."""
    header, blocks = _split_top_level_directives(source_dmd_path.read_text())
    kept_blocks = [b for b in blocks if not _directive_references_removed_object(b, removed_ids)]
    return header + "".join(kept_blocks)


def write_state(
    scene_dir: Path,
    inventory: SceneInventory,
    state: SceneState,
    output_dir: Path,
) -> None:
    """Write `output_dir/state_NN/house.dmd.yaml` and its `.objects_meta.json`.

    Args:
        scene_dir: Scene root (with `combined_house/house_furniture_welded.dmd.yaml`).
        inventory: The scene's SceneInventory.
        state: The state to write.
        output_dir: Output folder.
    """
    source_dmd_path = scene_dir / "combined_house" / "house_furniture_welded.dmd.yaml"
    filtered = emit_filtered_dmd(source_dmd_path, state.removed_ids)

    state_dir = output_dir / f"state_{state.state_index:02d}"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "house.dmd.yaml").write_text(filtered)

    objects_meta = [
        {
            "stable_id": stable_id,
            "category": inventory.objects[stable_id].category,
            "room_id": inventory.objects[stable_id].room_id,
            # Relative to the scenes root: <House|Room>/<scene_id>/.../<asset>.sdf.
            "asset_path": os.path.relpath(
                os.path.abspath(inventory.objects[stable_id].asset_path),
                os.path.abspath(scene_dir.parent.parent),
            ),
        }
        for stable_id in sorted(state.kept_ids)
    ]
    (state_dir / f"state_{state.state_index:02d}.objects_meta.json").write_text(
        json.dumps(objects_meta, indent=2)
    )


def write_manifest(
    scene_id: str,
    states: list[SceneState],
    config: SamplingConfig,
    output_dir: Path,
    source_scene_path: Path | None = None,
    num_objects_total: int | None = None,
) -> None:
    """Write `manifest.json` (keep_ratio, seed, per-state counts).

    Args:
        source_scene_path, num_objects_total: Optional fields, as in HSSD-CD's manifest.
    """
    manifest = {
        "scene_id": scene_id,
        # Relative to the scenes root: <House|Room>/<scene_id>/combined_house/house.dmd.yaml.
        "source_scene_path": (
            "/".join(Path(source_scene_path).parts[-4:]) if source_scene_path is not None else None
        ),
        "num_objects_total": num_objects_total,
        "keep_ratio": config.keep_ratio,
        "min_pairwise_diff": config.min_pairwise_diff,
        "seed": config.seed,
        "states": [
            {
                "name": f"state_{s.state_index:02d}",
                "handle": f"{scene_id}__state_{s.state_index:02d}",
                "state_index": s.state_index,
                "num_objects_kept": len(s.kept_ids),
                "num_kept": len(s.kept_ids),
                "num_removed": len(s.removed_ids),
            }
            for s in states
        ],
        "pairwise_jaccard_distances": [
            {"state_a": i, "state_b": j, "distance": d}
            for i, j, d in pairwise_jaccard_distances(states)
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
