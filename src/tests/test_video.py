import unittest
from unittest.mock import patch
import numpy as np
from pathlib import Path
from src.cinematography_tools.video import stream_frames, get_video_info, check_ffmpeg

class TestVideo(unittest.TestCase):
    @patch('src.cinematography_tools.video.subprocess.run')
    def test_check_ffmpeg(self, mock_run):
        self.assertTrue(check_ffmpeg())

if __name__ == '__main__':
    unittest.main()
