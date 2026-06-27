import unittest
import os
import tempfile
import json
from unittest.mock import patch
from pathlib import Path

from cinematography_tools.performance import (
    RunTimer,
    log_performance,
    get_correction_factor,
    get_perf_summary,
)

class TestPerformance(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.temp_dir.name) / "perf_log.jsonl"

        # Patch the paths in the module
        self.patcher1 = patch('cinematography_tools.performance.PERF_LOG_DIR', Path(self.temp_dir.name))
        self.patcher2 = patch('cinematography_tools.performance.PERF_LOG_PATH', self.log_path)
        self.patcher1.start()
        self.patcher2.start()

    def tearDown(self):
        self.patcher1.stop()
        self.patcher2.stop()
        self.temp_dir.cleanup()

    def test_run_timer(self):
        timer = RunTimer()
        with timer.phase("test_phase"):
            pass
        timer.finalize(video_duration=10.0, frames=100, mode="Test")

        self.assertTrue(self.log_path.exists())
        with open(self.log_path, 'r') as f:
            lines = f.readlines()
            self.assertEqual(len(lines), 1)
            data = json.loads(lines[0])
            self.assertEqual(data["mode"], "Test")
            self.assertIn("test_phase", data["phases"])

    def test_log_performance_legacy(self):
        log_performance(10.0, 30.0, 5.0, 4.0, "LegacyTest")
        self.assertTrue(self.log_path.exists())
        with open(self.log_path, 'r') as f:
            data = json.loads(f.readline())
            self.assertEqual(data["mode"], "LegacyTest")

    def test_correction_factor(self):
        # Empty log
        self.assertEqual(get_correction_factor(), 1.0)

        # Add some entries
        with open(self.log_path, 'w') as f:
            f.write(json.dumps({"error_ratio": 0.8}) + "\n")
            f.write(json.dumps({"error_ratio": 1.2}) + "\n")

        self.assertAlmostEqual(get_correction_factor(), 1.0)

    def test_perf_summary(self):
        self.assertEqual(get_perf_summary(), "Baseline (Initial Calibration)")

        with open(self.log_path, 'w') as f:
            f.write(json.dumps({}) + "\n")

        self.assertTrue(get_perf_summary().startswith("Calibrating"))

if __name__ == "__main__":
    unittest.main()
