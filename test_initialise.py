import sys
import unittest
from unittest.mock import MagicMock, patch

import initialise

class TestInitialise(unittest.TestCase):
    def test_xtra_tfms_default(self):
        tfms = initialise.xtra_tfms()
        # In the new torchvision implementation, xtra_tfms returns 3 transforms
        self.assertEqual(len(tfms), 3)

    def test_xtra_tfms_base_size(self):
        base_size = 400
        tfms = initialise.xtra_tfms(base_size=base_size)
        self.assertEqual(len(tfms), 3)

    def test_xtra_tfms_returns_list(self):
        tfms = initialise.xtra_tfms()
        self.assertIsInstance(tfms, list)

    def test_get_tfms(self):
        train_tfms, valid_tfms = initialise.get_tfms()
        self.assertIsNotNone(train_tfms)
        self.assertIsNotNone(valid_tfms)

    @patch('initialise.get_model_data')
    def test_get_model_data_exported(self, mock_get_model_data):
        mock_get_model_data.return_value = (MagicMock(), MagicMock())
        model, _ = initialise.get_model_data()
        self.assertIsNotNone(model)

if __name__ == '__main__':
    unittest.main()
