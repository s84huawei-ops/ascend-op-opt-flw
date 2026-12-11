"""Unit tests for NpuDevicePool serialization and metric parsing."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from lib.npu_runner import NpuDevicePool, parse_metrics_from_output


def test_npu_pool_serializes_single_device(tmp_path: Path) -> None:
    pool = NpuDevicePool(("0",), lock_dir=tmp_path)
    active = 0
    max_concurrent = 0
    lock = threading.Lock()

    def worker() -> None:
        nonlocal active, max_concurrent
        with pool.acquire(poll_interval_s=0.01) as dev:
            assert dev == "0"
            with lock:
                active += 1
                max_concurrent = max(max_concurrent, active)
            time.sleep(0.05)
            with lock:
                active -= 1

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert max_concurrent == 1


def test_parse_metrics_from_json_and_text() -> None:
    lat, ub, ovf = parse_metrics_from_output(
        'some logs\n{"latency_us": 84.5, "ub_used_bytes": 196608}\n'
    )
    assert lat == 84.5
    assert ub == 196608
    assert ovf is False

    lat2, ub2, ovf2 = parse_metrics_from_output(
        "ccec: error: Unified Buffer overflow: requested 294912 bytes exceeds UB size 262144\n"
        "ub_used_bytes=294912\n"
    )
    assert lat2 is None
    assert ub2 == 294912
    assert ovf2 is True
