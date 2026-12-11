"""Pack each scene folder of SceneSmith-CD into an uncompressed `<scene_id>.tar` for Hugging Face.

Writes `<dst>/SceneSmith_CD_{House,Room}/{train,test}/<scene_id>.tar`; top-level folders
(scenes-cd-meta/, scenes-cd-states/) are copied as is. Sources are never modified; tars are
verified by default.

Usage:
    python tar_scenesmith_cd.py --workers 4
    python tar_scenesmith_cd.py --scope room --splits test --only scene_121
"""

import argparse
import shutil
import tarfile
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_SCOPE_SRC_NAMES = {
    "house": "SceneSmith_CD_House",
    "room": "SceneSmith_CD_Room",
}

# Split-like top-level dirs that must never be swept whole into the passthrough copy, even if
# this run's --splits doesn't name them (e.g. a `failed/` dir from move_scene_splits.py).
KNOWN_SPLITS = {"train", "test", "val", "failed"}


def dir_stats(d: Path):
    """Return (file_count, total_bytes) for all regular files under d."""
    count = 0
    total = 0
    for p in d.rglob("*"):
        if p.is_file():
            count += 1
            total += p.stat().st_size
    return count, total


def tar_stats(tar_path: Path):
    """Return (file_count, total_bytes) for regular-file members of a tar."""
    count = 0
    total = 0
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if m.isfile():
                count += 1
                total += m.size
    return count, total


def tar_scene(scene_dir: Path, dst_tar: Path, overwrite: bool, verify: bool, dry_run: bool):
    """Tar one scene directory to dst_tar. Returns a result dict."""
    scene_id = scene_dir.name
    if dst_tar.exists() and not overwrite:
        return {"scene_id": scene_id, "status": "skipped"}

    if dry_run:
        return {"scene_id": scene_id, "status": "dry-run"}

    dst_tar.parent.mkdir(parents=True, exist_ok=True)
    partial = dst_tar.with_suffix(dst_tar.suffix + ".partial")

    start = time.time()
    with tarfile.open(partial, "w") as tf:
        tf.add(scene_dir, arcname=scene_id)
    partial.replace(dst_tar)
    elapsed = time.time() - start

    result = {
        "scene_id": scene_id,
        "status": "written",
        "bytes": dst_tar.stat().st_size,
        "elapsed": elapsed,
    }

    if verify:
        src_count, src_bytes = dir_stats(scene_dir)
        tar_count, tar_bytes = tar_stats(dst_tar)
        if src_count != tar_count or src_bytes != tar_bytes:
            result["status"] = "verify_failed"
            result["detail"] = (
                f"src(files={src_count}, bytes={src_bytes}) != "
                f"tar(files={tar_count}, bytes={tar_bytes})"
            )
        else:
            result["verified"] = True

    return result


def copy_passthrough(src_root: Path, dst_root: Path, split_names, dry_run: bool):
    """Copy every top-level entry of `src_root` except split folders (any known split name)."""
    exclude = set(split_names) | (KNOWN_SPLITS & {p.name for p in src_root.iterdir()})
    for entry in sorted(src_root.iterdir()):
        if entry.name in exclude:
            continue
        dst_entry = dst_root / entry.name
        if dry_run:
            print(f"[dry-run] copy passthrough: {entry} -> {dst_entry}")
            continue
        if dst_entry.exists():
            print(f"skip passthrough (exists): {dst_entry}")
            continue
        print(f"copy passthrough: {entry.name}")
        if entry.is_dir():
            shutil.copytree(entry, dst_entry)
        else:
            dst_root.mkdir(parents=True, exist_ok=True)
            shutil.copy2(entry, dst_entry)


def package_variant(src: Path, dst: Path, args) -> list[dict]:
    """Tar every scene dir under src/<split> for split in args.splits into dst/<split>/*.tar,
    then copy through everything else at src's top level. Returns the per-scene result list."""
    if not src.is_dir():
        print(f"warning: variant src does not exist, skipping: {src}")
        return []

    jobs = []
    for split in args.splits:
        split_dir = src / split
        if not split_dir.is_dir():
            print(f"warning: split dir missing, skipping: {split_dir}")
            continue
        for entry in sorted(split_dir.iterdir()):
            if not entry.is_dir():
                # loose file directly under split dir: copy through as-is
                dst_file = dst / split / entry.name
                if args.dry_run:
                    print(f"[dry-run] copy loose file: {entry} -> {dst_file}")
                elif not dst_file.exists() or args.overwrite:
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(entry, dst_file)
                continue
            if args.only is not None and entry.name not in args.only:
                continue
            dst_tar = dst / split / f"{entry.name}.tar"
            jobs.append((entry, dst_tar))

    print(f"src={src} dst={dst}")
    print(f"found {len(jobs)} scene directories to package across splits={args.splits}")

    if args.dry_run:
        for scene_dir, dst_tar in jobs:
            print(f"[dry-run] tar: {scene_dir} -> {dst_tar}")
        copy_passthrough(src, dst, set(args.splits), dry_run=True)
        return []

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(tar_scene, scene_dir, dst_tar, args.overwrite, args.verify, False): scene_dir.name
            for scene_dir, dst_tar in jobs
        }
        for fut in as_completed(futures):
            scene_id = futures[fut]
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                r = {"scene_id": scene_id, "status": "failed", "detail": str(e)}
            results.append(r)
            if r["status"] == "written":
                mb = r["bytes"] / 1e6
                print(f"[{r['status']}] {r['scene_id']}: {mb:.1f}MB in {r['elapsed']:.1f}s"
                      + ("  verified" if r.get("verified") else ""))
            elif r["status"] == "verify_failed":
                print(f"[VERIFY FAILED] {r['scene_id']}: {r.get('detail')}")
            elif r["status"] == "failed":
                print(f"[FAILED] {r['scene_id']}: {r.get('detail')}")
            else:
                print(f"[{r['status']}] {r['scene_id']}")

    # Only copy passthrough entries once (only makes sense if all scenes were requested,
    # but doing it unconditionally is harmless/idempotent and keeps the tree complete).
    copy_passthrough(src, dst, set(args.splits), dry_run=False)

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--scope", choices=["house", "room"], action="append", default=None,
        help="Which variant(s) to package (repeatable). Default: both house and room.",
    )
    repo_data = Path(__file__).resolve().parents[2] / "data"
    parser.add_argument("--src-root", type=Path, default=repo_data,
                         help="Root containing SceneSmith_CD_House / SceneSmith_CD_Room.")
    parser.add_argument("--dst", type=Path, default=repo_data / "SceneSmith_CD_tar",
                         help="Combined destination root -- each variant lands in its own "
                         "same-named subfolder here.")
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--only", nargs="*", default=None, help="Restrict to these scene ids")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Re-open each written tar and compare file count/bytes against the source dir. "
        "Default on (unlike the HSSD reference) -- these tars are headed to HuggingFace, where a "
        "silently truncated one is expensive to discover later.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    src_root = args.src_root.expanduser()
    dst_root = args.dst.expanduser()
    scopes = args.scope or ["house", "room"]

    all_results: dict[str, list[dict]] = {}
    for scope in scopes:
        variant_name = _SCOPE_SRC_NAMES[scope]
        src = src_root / variant_name
        dst = dst_root / variant_name
        print(f"\n=== {scope} ({variant_name}) ===")
        all_results[scope] = package_variant(src, dst, args)

    if args.dry_run:
        return

    written = sum(1 for rs in all_results.values() for r in rs if r["status"] == "written")
    skipped = sum(1 for rs in all_results.values() for r in rs if r["status"] == "skipped")
    failed = sum(1 for rs in all_results.values() for r in rs if r["status"] in ("failed", "verify_failed"))
    total_bytes = sum(r.get("bytes", 0) for rs in all_results.values() for r in rs if r["status"] == "written")
    print(
        f"\nSummary: {written} written, {skipped} skipped, {failed} failed, "
        f"{total_bytes / 1e9:.2f}GB written"
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
