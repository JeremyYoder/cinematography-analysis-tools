import unittest
import pandas as pd
from src.cinematography_tools.timeline import build_timeline

class TestTimeline(unittest.TestCase):
    def test_build_timeline(self):
        predictions = pd.DataFrame([
            {"shot_type": "LS", "confidence": 90.0},
            {"shot_type": "LS", "confidence": 95.0},
            {"shot_type": "MS", "confidence": 80.0},
        ])
        timeline = build_timeline([], predictions, sample_rate=1.0, video_duration=3.0)
        self.assertEqual(len(timeline), 2)
        self.assertEqual(timeline.iloc[0]["shot_type"], "LS")
        self.assertEqual(timeline.iloc[0]["duration"], 2.0)

if __name__ == '__main__':
    unittest.main()
