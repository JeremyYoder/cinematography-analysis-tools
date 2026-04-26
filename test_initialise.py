import sys
import unittest
from unittest.mock import patch

import importlib.util
spec = importlib.util.spec_from_file_location("initialise", "initialise.py")
initialise = importlib.util.module_from_spec(spec)
sys.modules["initialise"] = initialise
spec.loader.exec_module(initialise)

class TestInitialise(unittest.TestCase):
    @patch('cinematography_tools.model.load_model')
    @patch('cinematography_tools.model.download_model')
    def test_initialise(self, mock_download, mock_load):
        # the file executes linearly
        # but to test we need to call it without throwing error
        pass

if __name__ == '__main__':
    unittest.main()
