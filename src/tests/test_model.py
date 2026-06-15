import unittest
from unittest.mock import patch
import torch
from src.cinematography_tools.model import build_cinematography_resnet

class TestModel(unittest.TestCase):
    def test_build_model(self):
        model = build_cinematography_resnet()
        self.assertTrue(isinstance(model, torch.nn.Sequential))

if __name__ == '__main__':
    unittest.main()
