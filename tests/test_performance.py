import unittest
import json
import tempfile
import os
from unittest.mock import patch

class TestPerformance(unittest.TestCase):
    def test_run_timer(self):
        from cinematography_tools.performance import RunTimer

        with tempfile.TemporaryDirectory() as tmpdir:
            import pathlib
            tmp_path = pathlib.Path(tmpdir) / "perf.jsonl"
            tmp_dir = pathlib.Path(tmpdir)

            import cinematography_tools.performance as perf
            original_path = perf.PERF_LOG_PATH
            original_dir = perf.PERF_LOG_DIR

            perf.PERF_LOG_PATH = tmp_path
            perf.PERF_LOG_DIR = tmp_dir

            try:
                timer = RunTimer()
                with timer.phase("test_phase"):
                    pass

                # Mock print so we don't spam stdout during tests
                with patch('builtins.print'):
                    timer.finalize(video_duration=10.0, frames=5, mode="Test", est_time=1.0)

                # Check log was written
                self.assertTrue(tmp_path.exists())

                with open(tmp_path, "r") as f:
                    content = f.read()
                    data = json.loads(content)

                self.assertEqual(data["mode"], "Test")
                self.assertEqual(data["video_duration_s"], 10.0)
                self.assertEqual(data["frames_processed"], 5)
                self.assertIn("test_phase", data["phases"])
            finally:
                perf.PERF_LOG_PATH = original_path
                perf.PERF_LOG_DIR = original_dir

if __name__ == "__main__":
    unittest.main()
