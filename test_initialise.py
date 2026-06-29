import sys
import unittest
from unittest.mock import MagicMock, patch

import initialise

class TestInitialise(unittest.TestCase):
    def test_exports(self):
        self.assertTrue(hasattr(initialise, 'get_tfms'))
        self.assertTrue(hasattr(initialise, 'xtra_tfms'))
        self.assertTrue(hasattr(initialise, 'get_model_data'))

        self.assertEqual(initialise.__all__, ["get_tfms", "xtra_tfms", "get_model_data"])

if __name__ == '__main__':
    unittest.main()
