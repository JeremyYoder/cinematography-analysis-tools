import sys
import unittest
from unittest.mock import MagicMock, patch
import importlib.util

class TestInitialise(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("initialise", "initialise.py")
        cls.initialise = importlib.util.module_from_spec(spec)
        sys.modules["initialise"] = cls.initialise
        spec.loader.exec_module(cls.initialise)

    def test_xtra_tfms_default(self):
        tfms = self.initialise.xtra_tfms()
        # The new transforms logic returns 3 transforms:
        # RandomErasing, RandomPerspective, RandomAffine
        self.assertEqual(len(tfms), 3)

    def test_xtra_tfms_base_size(self):
        # We don't have box_dim usage in the new torchvision transforms,
        # but we should still be able to call it with a base_size without crashing.
        base_size = 400
        tfms = self.initialise.xtra_tfms(base_size=base_size)
        self.assertEqual(len(tfms), 3)

    def test_xtra_tfms_returns_list(self):
        tfms = self.initialise.xtra_tfms()
        self.assertIsInstance(tfms, list)

        # Verify they are actual torchvision transforms
        import torchvision.transforms as T
        from torchvision.transforms import RandomErasing, RandomPerspective, RandomAffine

        # In the new xtra_tfms logic, the exact types are:
        self.assertIsInstance(tfms[0], RandomErasing)
        self.assertIsInstance(tfms[1], RandomPerspective)
        self.assertIsInstance(tfms[2], RandomAffine)

if __name__ == '__main__':
    unittest.main()
