#!/usr/bin/env python3
"""Run every check in tests/. No pytest dependency: these run anywhere Python does.

The test files are independent (each its own process, its own temporary folders), so
they run side by side, slowest first: the whole suite takes about as long as its
slowest file instead of the sum (~3 min). The files that talk to a fake eye-tracker
bridge on the real bridge port (5555) cannot overlap, so they run one after another.

    python run_tests.py              all, in parallel
    python run_tests.py -j 1         one at a time (the old way)
    python run_tests.py zest block2  only files whose name contains one of these words
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
#: Slow files start first, so they never become the tail (measured 1 Dec).
SLOW_FIRST = ("test_tracker_calibration", "test_blind_spot_map", "test_photometer_and_tracker",
              "test_perimetry", "test_blind_spot_search", "test_safeguards", "test_sita_fast")
#: These open the eye-tracker bridge's port: never two at once.
SAME_PORT = ("test_tracker_calibration", "test_safeguards", "test_photometer_and_tracker")


def run_one(test: pathlib.Path):
    t0 = time.perf_counter()
    result = subprocess.run([sys.executable, str(test)], capture_output=True, text=True,
                            encoding="utf-8", errors="replace",
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return test, result, time.perf_counter() - t0


def run_group(tests):
    return [run_one(t) for t in tests]


def main(argv) -> int:
    jobs = os.cpu_count() or 4
    if argv[:1] == ["-j"] and len(argv) >= 2:
        jobs, argv = max(1, int(argv[1])), argv[2:]
    tests = sorted(HERE.joinpath("tests").glob("test_*.py"))
    if argv:
        tests = [t for t in tests if any(word in t.stem for word in argv)]
    if not tests:
        print("no tests found")
        return 1
    tests.sort(key=lambda t: (SLOW_FIRST.index(t.stem) if t.stem in SLOW_FIRST
                              else len(SLOW_FIRST), t.stem))

    t0 = time.perf_counter()
    groups = [[t for t in tests if t.stem in SAME_PORT]]
    groups += [[t] for t in tests if t.stem not in SAME_PORT]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = [r for group in pool.map(run_group, [g for g in groups if g]) for r in group]

    passed, failed = 0, []
    for test, result, seconds in sorted(results, key=lambda r: r[0].stem):
        if result.returncode == 0:
            print(f"PASS  {test.stem}  ({seconds:.0f} s)")
            passed += 1
        else:
            print(f"FAIL  {test.stem}  ({seconds:.0f} s)")
            for line in (result.stdout + result.stderr).strip().splitlines()[-15:]:
                print("      " + line)
            failed.append(test.stem)

    print()
    print(f"{passed} passed, {len(failed)} failed  in {time.perf_counter() - t0:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
