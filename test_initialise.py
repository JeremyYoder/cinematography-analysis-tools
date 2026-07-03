import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
import initialise

class TestInitialise(unittest.TestCase):
    def test_imports(self):
        self.assertTrue(hasattr(initialise, 'get_tfms'))
        self.assertTrue(hasattr(initialise, 'xtra_tfms'))
        self.assertTrue(hasattr(initialise, 'get_model_data'))

if __name__ == '__main__':
    unittest.main()
