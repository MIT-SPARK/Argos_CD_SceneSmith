"""Tests for scripts/change_detection/parallel_scenes.py (imported by path; scripts/ is not a package)."""

from __future__ import annotations

import logging
import sys
import time

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "change_detection"))

from parallel_scenes import run_scenes_parallel  # noqa: E402


def _logger():
    logger = logging.getLogger("test_cd_parallel_scenes")
    logger.setLevel(logging.CRITICAL)  # keep test output quiet
    return logger


def _quick_worker(scene_id: str, process_index: int = 0) -> None:
    """A trivial worker that does nothing -- exercises the success path."""


def _failing_worker(scene_id: str, process_index: int = 0) -> None:
    raise ValueError(f"deliberate failure for {scene_id}")


def _memory_hog_worker(scene_id: str, target_mb: int, process_index: int = 0) -> None:
    """Allocates and holds `target_mb` MB, then sleeps -- long enough for the parent's
    memory-guard poll loop to observe the RSS and kill this process before it exits on its own."""
    _buf = bytearray(target_mb * 1024 * 1024)
    _buf[0] = 1  # touch it so the allocation is actually committed, not just reserved.
    time.sleep(30.0)


def test_successful_scenes_report_no_failures(tmp_path):
    error_log = tmp_path / "errors.log"
    failed = run_scenes_parallel(
        scene_ids=["scene_a", "scene_b"],
        worker_fn=_quick_worker,
        args_for_scene=lambda scene_id: (scene_id,),
        jobs=2,
        error_log_path=error_log,
        logger=_logger(),
    )
    assert failed == []


def test_failing_scene_is_logged_with_traceback(tmp_path):
    error_log = tmp_path / "errors.log"
    failed = run_scenes_parallel(
        scene_ids=["scene_a"],
        worker_fn=_failing_worker,
        args_for_scene=lambda scene_id: (scene_id,),
        jobs=1,
        error_log_path=error_log,
        logger=_logger(),
    )
    assert len(failed) == 1
    scene_id, error = failed[0]
    assert scene_id == "scene_a"
    assert "ValueError" in error
    assert "deliberate failure" in error

    log_text = error_log.read_text()
    assert "scene_a\t" in log_text
    assert "ValueError" in log_text


def test_memory_guard_kills_and_logs_scene_exceeding_limit(tmp_path):
    """A scene over memory_limit_gb must be killed and logged with the memory limit as the reason."""
    error_log = tmp_path / "errors.log"
    # 300MB allocation against a 0.05GB (50MB) limit -- comfortably over, no real Drake/GPU
    # dependency needed to exercise the guard.
    failed = run_scenes_parallel(
        scene_ids=["scene_hog"],
        worker_fn=_memory_hog_worker,
        args_for_scene=lambda scene_id: (scene_id, 300),
        jobs=1,
        error_log_path=error_log,
        logger=_logger(),
        memory_limit_gb=0.05,
    )
    assert len(failed) == 1
    scene_id, error = failed[0]
    assert scene_id == "scene_hog"
    assert "killed" in error
    assert "memory_limit_gb=" in error

    log_text = error_log.read_text()
    assert "scene_hog\t" in log_text
    assert "killed" in log_text


def test_memory_guard_does_not_affect_scenes_under_the_limit(tmp_path):
    error_log = tmp_path / "errors.log"
    failed = run_scenes_parallel(
        scene_ids=["scene_small"],
        worker_fn=_quick_worker,
        args_for_scene=lambda scene_id: (scene_id,),
        jobs=1,
        error_log_path=error_log,
        logger=_logger(),
        memory_limit_gb=95.0,
    )
    assert failed == []
