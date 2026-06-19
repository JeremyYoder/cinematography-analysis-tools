import unittest
import tempfile
import json
import time
from unittest.mock import patch
from pathlib import Path

from cinematography_tools.performance import RunTimer, _get_hardware_context, get_correction_factor, PERF_LOG_PATH

class TestPerformance(unittest.TestCase):
    def test_hardware_context(self):
        ctx = _get_hardware_context()
        self.assertIn("arch", ctx)
        self.assertIn("python", ctx)
        self.assertIn("os", ctx)

    @patch('cinematography_tools.performance.PERF_LOG_DIR', Path(tempfile.gettempdir()))
    @patch('cinematography_tools.performance.PERF_LOG_PATH', Path(tempfile.gettempdir()) / "perf_log.jsonl")
    def test_run_timer(self):
        # Ensure log file doesn't exist before test
        log_path = Path(tempfile.gettempdir()) / "perf_log.jsonl"
        if log_path.exists():
            log_path.unlink()

        timer = RunTimer()
        with timer.phase("test_phase"):
            time.sleep(0.01)

        timer.finalize(video_duration=10.0, frames=24, mode="Test Mode", est_time=1.0)

        self.assertTrue(log_path.exists())

        with open(log_path, "r") as f:
            lines = f.readlines()
            self.assertEqual(len(lines), 1)
            entry = json.loads(lines[0])

            self.assertEqual(entry["mode"], "Test Mode")
            self.assertEqual(entry["video_duration_s"], 10.0)
            self.assertEqual(entry["frames_processed"], 24)
            self.assertIn("test_phase", entry["phases"])

    @patch('cinematography_tools.performance.PERF_LOG_PATH', Path(tempfile.gettempdir()) / "perf_log_correction.jsonl")
    def test_get_correction_factor(self):
        log_path = Path(tempfile.gettempdir()) / "perf_log_correction.jsonl"
        if log_path.exists():
            log_path.unlink()

        # Without file, it should be 1.0
        self.assertEqual(get_correction_factor(), 1.0)

        # Write some dummy entries
        entries = [
            {"error_ratio": 1.2},
            {"error_ratio": 0.8},
            {"error_ratio": 1.0}
        ]
        with open(log_path, "w") as f:
            for entry in entries:
                f.write(json.dumps(entry) + "\n")

        self.assertEqual(get_correction_factor(), 1.0) # Average of 1.2, 0.8, 1.0
