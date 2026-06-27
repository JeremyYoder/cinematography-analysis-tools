import unittest
import sys
from unittest.mock import MagicMock, patch
import os

class TestExportONNX(unittest.TestCase):
    @patch.dict(sys.modules, {'cinematography_tools.model': MagicMock(), 'torch': MagicMock()})
    def test_export_to_onnx(self):
        import cinematography_tools.export_onnx as export_onnx
        import torch

        # Mock load_model
        export_onnx.load_model = MagicMock(return_value=(MagicMock(), None))

        # We need to mock os.path.getsize because we are mocking torch.onnx.export
        # and no file is actually created
        with patch('os.path.getsize', return_value=1024*1024):
            export_onnx.export_to_onnx(output_path="/tmp/test.onnx")

        torch.onnx.export.assert_called_once()

if __name__ == "__main__":
    unittest.main()
