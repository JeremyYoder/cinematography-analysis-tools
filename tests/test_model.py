import unittest
import torch
from unittest.mock import MagicMock, patch
from cinematography_tools.model import load_model, build_cinematography_resnet

class TestModel(unittest.TestCase):
    @patch('cinematography_tools.model.torch.load')
    @patch('cinematography_tools.model.Path.exists')
    def test_load_model_mocked(self, mock_exists, mock_load):
        mock_exists.return_value = True
        mock_load.return_value = {} # Mock empty state dict or whatever works

        with patch('torch.nn.Module.load_state_dict'): # To ignore empty dict error
            model, data = load_model(path_base=None)
            self.assertIsInstance(model, torch.nn.Module)
            self.assertIsNone(data)

    def test_cinematic_resnet_forward(self):
        model = build_cinematography_resnet()
        model.eval() # Set to eval mode to avoid batch norm error with batch size 1
        tensor = torch.zeros(1, 3, 224, 224)
        output = model(tensor)
        self.assertEqual(output.shape, (1, 5))

if __name__ == '__main__':
    unittest.main()
