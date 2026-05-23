import unittest
from pathlib import Path
import tempfile
import shutil
import json
import time
import sys
import os
from unittest.mock import patch

sys.path.insert(0, os.path.abspath('src'))

from cinematography_tools.performance import RunTimer, _get_hardware_context, log_performance, get_correction_factor, get_perf_summary

class TestPerformance(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.perf_log_path = self.temp_dir / "perf_log.jsonl"

        # Patch the constants
        self.patcher_dir = patch('cinematography_tools.performance.PERF_LOG_DIR', self.temp_dir)
        self.patcher_path = patch('cinematography_tools.performance.PERF_LOG_PATH', self.perf_log_path)

        self.patcher_dir.start()
        self.patcher_path.start()

    def tearDown(self):
        self.patcher_dir.stop()
        self.patcher_path.stop()
        shutil.rmtree(self.temp_dir)

    def test_run_timer(self):
        timer = RunTimer()
        with timer.phase("test_phase"):
            time.sleep(0.01)

        self.assertIn("test_phase", timer._phases)
        self.assertGreater(timer._phases["test_phase"], 0)

        # Test finalize without stdout output noise
        with patch('sys.stdout', open(os.devnull, 'w')):
            timer.finalize(video_duration=10.0, frames=10, mode="TestMode", est_time=1.0)

        self.assertTrue(self.perf_log_path.exists())
        with open(self.perf_log_path, 'r') as f:
            data = json.loads(f.readline())
            self.assertEqual(data["mode"], "TestMode")
            self.assertEqual(data["video_duration_s"], 10.0)
            self.assertEqual(data["frames_processed"], 10)
            self.assertIn("test_phase", data["phases"])
            self.assertIn("hardware", data)

    def test_log_performance_legacy(self):
        log_performance(video_duration=5.0, fps=24.0, est_time=1.0, actual_time=0.5, mode_name="LegacyMode")

        self.assertTrue(self.perf_log_path.exists())
        with open(self.perf_log_path, 'r') as f:
            data = json.loads(f.readline())
            self.assertEqual(data["mode"], "LegacyMode")
            self.assertEqual(data["error_ratio"], 0.5)

    def test_get_correction_factor_and_summary(self):
        self.assertEqual(get_correction_factor(), 1.0)
        self.assertEqual(get_perf_summary(), "Baseline (Initial Calibration)")

        # Add some fake log entries
        with open(self.perf_log_path, 'w') as f:
            for r in [0.5, 0.5, 0.5, 0.5, 0.5]:
                f.write(json.dumps({"error_ratio": r}) + "\n")

        self.assertEqual(get_correction_factor(), 0.5)
        self.assertTrue(get_perf_summary().startswith("Tuned"))

if __name__ == '__main__':
    unittest.main()
