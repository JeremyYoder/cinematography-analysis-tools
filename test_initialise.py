import unittest
import importlib.util
import sys
from torchvision.transforms import RandomErasing, RandomPerspective, RandomAffine

import initialise

class TestInitialise(unittest.TestCase):
    def test_xtra_tfms_default(self):
        tfms = initialise.xtra_tfms()
        self.assertEqual(len(tfms), 3)

    def test_xtra_tfms_returns_list(self):
        tfms = initialise.xtra_tfms()
        self.assertIsInstance(tfms, list)
        self.assertIsInstance(tfms[0], RandomErasing)
        self.assertIsInstance(tfms[1], RandomPerspective)
        self.assertIsInstance(tfms[2], RandomAffine)

if __name__ == '__main__':
    unittest.main()
