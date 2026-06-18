import unittest
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, mock_open

from cinematography_tools.performance import RunTimer, _get_hardware_context, get_correction_factor, get_perf_summary

class TestPerformance(unittest.TestCase):
    def test_hardware_context(self):
        ctx = _get_hardware_context()
        self.assertIn("arch", ctx)
        self.assertIn("python", ctx)
        self.assertIn("os", ctx)

    @patch('cinematography_tools.performance.PERF_LOG_DIR', Path(tempfile.gettempdir()))
    @patch('cinematography_tools.performance.PERF_LOG_PATH', Path(tempfile.gettempdir()) / "test_perf_log.jsonl")
    def test_run_timer(self):
        import time
        from cinematography_tools import performance

        # Clean up any existing file
        if performance.PERF_LOG_PATH.exists():
            os.remove(performance.PERF_LOG_PATH)

        timer = RunTimer()
        with timer.phase("test_phase"):
            time.sleep(0.1)

        timer.finalize(video_duration=10.0, frames=10, mode="test", est_time=1.0)

        self.assertTrue(performance.PERF_LOG_PATH.exists())

        with open(performance.PERF_LOG_PATH, 'r') as f:
            lines = f.readlines()
            self.assertEqual(len(lines), 1)
            data = json.loads(lines[0])
            self.assertEqual(data["mode"], "test")
            self.assertEqual(data["video_duration_s"], 10.0)
            self.assertEqual(data["frames_processed"], 10)
            self.assertIn("test_phase", data["phases"])
            self.assertGreaterEqual(data["phases"]["test_phase"], 0.09)

    @patch('cinematography_tools.performance.PERF_LOG_PATH', Path(tempfile.gettempdir()) / "test_perf_log2.jsonl")
    def test_correction_factor(self):
        from cinematography_tools import performance
        if performance.PERF_LOG_PATH.exists():
            os.remove(performance.PERF_LOG_PATH)

        # Baseline
        self.assertEqual(get_correction_factor(), 1.0)
        self.assertEqual(get_perf_summary(), "Baseline (Initial Calibration)")

        # Write some dummy data
        entries = [
            {"error_ratio": 0.5},
            {"error_ratio": 1.5},
            {"error_ratio": 1.0},
        ]

        with open(performance.PERF_LOG_PATH, 'w') as f:
            for entry in entries:
                f.write(json.dumps(entry) + '\n')

        self.assertEqual(get_correction_factor(), 1.0)

        # Add 3 more lines so it's > 5
        entries = [
            {"error_ratio": 1.0},
            {"error_ratio": 1.0},
            {"error_ratio": 1.0},
        ]
        with open(performance.PERF_LOG_PATH, 'a') as f:
            for entry in entries:
                f.write(json.dumps(entry) + '\n')

        summary = get_perf_summary()
        self.assertTrue(summary.startswith("Tuned"))

if __name__ == '__main__':
    unittest.main()
