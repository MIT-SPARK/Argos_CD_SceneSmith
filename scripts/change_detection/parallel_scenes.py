"""Run a per-scene worker over many scenes, up to `jobs` at a time (as in HSSD-CD).

Each scene runs in its own `spawn`ed process, so a native Drake/VTK crash only loses that
scene (`multiprocessing.Pool` would fail every pending task). `worker_fn` must accept a
`process_index` keyword (its tqdm line). With `memory_limit_gb`, a scene whose process exceeds
that RSS is killed and logged as a failure, since one renderer build can take 10-30+ GB.
"""

from __future__ import annotations

import logging
import multiprocessing
import signal
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import psutil
from tqdm import tqdm

# After SIGTERM, how long to wait for a graceful exit before escalating to SIGKILL.
_KILL_GRACE_PERIOD_S = 5.0
# How often (in poll ticks, ~0.2s each) to check RSS -- checking every tick is cheap (one
# psutil.Process().memory_info() syscall per running process) so no separate cadence is needed.
_POLL_INTERVAL_S = 0.2


def _worker_entrypoint(
    worker_fn: Callable[..., None],
    error_queue: multiprocessing.Queue,
    args: tuple[Any, ...],
    slot: int,
) -> None:
    """Child-process entry point; sends a Python traceback to the parent before re-raising."""
    try:
        worker_fn(*args, process_index=slot)
    except Exception:
        error_queue.put(traceback.format_exc())
        raise


def _harvest_process(
    proc: multiprocessing.Process,
    error_queue: multiprocessing.Queue,
) -> str | None:
    """Waits for an already-finished-or-finishing process to fully exit, reaps it, and returns an
    error string (None on success)."""
    tb_text = None
    while proc.is_alive() or not error_queue.empty():
        try:
            tb_text = error_queue.get(timeout=0.2)
            break
        except Exception:
            pass
    proc.join()

    if proc.exitcode == 0:
        return None
    if proc.exitcode is not None and proc.exitcode < 0:
        sig = signal.Signals(-proc.exitcode)
        return f"crashed with signal {sig.name} ({-proc.exitcode})"
    if tb_text:
        return tb_text
    return f"exited with code {proc.exitcode} (no traceback captured -- see logs above)"


def _rss_gb(pid: int) -> float | None:
    """Current RSS of `pid` in GB, or None if the process has already exited/is inaccessible."""
    try:
        return psutil.Process(pid).memory_info().rss / 1e9
    except psutil.NoSuchProcess:
        return None


def run_scenes_parallel(
    scene_ids: list[str],
    worker_fn: Callable[..., None],
    args_for_scene: Callable[[str], tuple[Any, ...]],
    jobs: int,
    error_log_path: Path,
    logger: logging.Logger,
    desc: str | None = None,
    memory_limit_gb: float | None = None,
) -> list[tuple[str, str]]:
    """Run `worker_fn(*args_for_scene(scene_id), process_index=slot)` for every scene.

    Args:
        memory_limit_gb: Kill and record as failed any scene whose process exceeds this RSS.

    Returns `[(scene_id, error), ...]`; each failure is also appended to `error_log_path` as it
    happens.
    """
    mp_ctx = multiprocessing.get_context("spawn")
    failed_scenes: list[tuple[str, str]] = []
    num_slots = max(1, jobs)

    pending = list(scene_ids)
    running: dict[multiprocessing.Process, tuple[str, multiprocessing.Queue, int]] = {}
    # pid -> (scene_id, kill time, RSS) of processes killed for memory, to report the real reason.
    memory_killed: dict[int, tuple[str, float, float]] = {}
    free_slots = set(range(num_slots))
    pbar = tqdm(total=len(scene_ids), desc=desc, position=num_slots)
    try:
        while pending or running:
            while pending and len(running) < num_slots:
                scene_id = pending.pop(0)
                slot = min(free_slots)
                free_slots.discard(slot)
                logger.info(f"Scene {scene_id}: starting.")
                error_queue: multiprocessing.Queue = mp_ctx.Queue()
                proc = mp_ctx.Process(
                    target=_worker_entrypoint,
                    args=(worker_fn, error_queue, args_for_scene(scene_id), slot),
                )
                proc.start()
                running[proc] = (scene_id, error_queue, slot)

            if memory_limit_gb is not None:
                for proc, (scene_id, _error_queue, _slot) in list(running.items()):
                    if proc.exitcode is not None or proc.pid is None:
                        continue  # already finishing; let the normal harvest path handle it.
                    rss_gb = _rss_gb(proc.pid)
                    if rss_gb is None:
                        continue
                    if proc.pid in memory_killed:
                        # Already sent SIGTERM; escalate to SIGKILL after the grace period.
                        _, terminated_at, _ = memory_killed[proc.pid]
                        if time.time() - terminated_at > _KILL_GRACE_PERIOD_S and proc.is_alive():
                            proc.kill()
                        continue
                    if rss_gb > memory_limit_gb:
                        logger.error(
                            f"Scene {scene_id}: RSS {rss_gb:.1f}GB exceeded "
                            f"memory_limit_gb={memory_limit_gb:.1f} -- terminating."
                        )
                        memory_killed[proc.pid] = (scene_id, time.time(), rss_gb)
                        proc.terminate()

            finished = [p for p in running if p.exitcode is not None]
            if not finished:
                time.sleep(_POLL_INTERVAL_S)
                continue

            for proc in finished:
                scene_id, error_queue, slot = running.pop(proc)
                free_slots.add(slot)
                if proc.pid is not None and proc.pid in memory_killed:
                    _, _, rss_gb_at_kill = memory_killed.pop(proc.pid)
                    error = (
                        f"killed: RSS {rss_gb_at_kill:.1f}GB exceeded "
                        f"memory_limit_gb={memory_limit_gb:.1f}"
                    )
                    proc.join()
                else:
                    error = _harvest_process(proc, error_queue)
                pbar.update(1)
                if error is not None:
                    logger.error(f"Scene {scene_id}: {error}, skipping.")
                    failed_scenes.append((scene_id, error))
                    with error_log_path.open("a") as f:
                        f.write(f"{scene_id}\t{error}\n")
    finally:
        pbar.close()

    return failed_scenes
