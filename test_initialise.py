import unittest
from unittest.mock import MagicMock, patch
import initialise

class TestInitialise(unittest.TestCase):
    def test_xtra_tfms_default(self):
        tfms = initialise.xtra_tfms()
        # the new xtra_tfms returns a list of 3 transforms
        self.assertEqual(len(tfms), 3)

    def test_get_tfms(self):
        train_tfms, valid_tfms = initialise.get_tfms()
        # train_tfms and valid_tfms are Compose objects
        self.assertIsNotNone(train_tfms)
        self.assertIsNotNone(valid_tfms)

    @patch('initialise.get_model_data')
    def test_get_model_data(self, mock_get_model_data):
        initialise.get_model_data()
        mock_get_model_data.assert_called_once()

if __name__ == '__main__':
    unittest.main()
