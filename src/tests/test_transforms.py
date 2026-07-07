import unittest
from unittest.mock import patch

from cinematography_tools.transforms import xtra_tfms
import torchvision.transforms as T

class TestInitialise(unittest.TestCase):
    def test_xtra_tfms_default(self):
        tfms = xtra_tfms()
        self.assertEqual(len(tfms), 3)

    @patch('cinematography_tools.transforms.T.RandomErasing')
    def test_xtra_tfms_base_size_patched(self, mock_random_erasing):
        base_size = 400
        xtra_tfms(base_size=base_size)
        mock_random_erasing.assert_called_with(p=0.8, scale=(0.02, 0.33), value='random')

    def test_xtra_tfms_returns_list(self):
        tfms = xtra_tfms()
        self.assertIsInstance(tfms, list)
        self.assertTrue(all(isinstance(t, (T.RandomErasing, T.RandomPerspective, T.RandomAffine)) for t in tfms))

if __name__ == '__main__':
    unittest.main()
