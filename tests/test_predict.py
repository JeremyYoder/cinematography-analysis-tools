from unittest.mock import MagicMock, patch
import torch
from PIL import Image
from cinematography_tools.predict import predict_image

def test_predict_image():
    # Mock model
    mock_model = MagicMock(spec=torch.nn.Module)

    # Setup mock device
    mock_param = MagicMock()
    mock_param.device = torch.device('cpu')
    mock_model.parameters.return_value = iter([mock_param])

    # Mock the forward pass to return some logits
    # SHOT_TYPES is ["CS", "ECS", "FS", "LS", "MS"]
    # We'll make the highest logit the 5th one (index 4) which corresponds to "MS".
    logits = torch.tensor([[-2.0, -1.0, -3.0, 0.0, 5.0]])
    mock_model.return_value = logits

    # Create a dummy image
    img = Image.new('RGB', (10, 10))

    with patch('cinematography_tools.transforms.get_inference_transforms') as mock_get_tfms:
        # The transform should return a dummy tensor
        mock_tfms = MagicMock()
        mock_tfms.return_value = torch.zeros(3, 224, 224)
        mock_get_tfms.return_value = mock_tfms

        result = predict_image(mock_model, img)

        # Verify the top prediction is MS based on the logits we provided
        assert result['shot_type'] == 'MS'
        assert result['file'] == 'in-memory'
        assert 'confidence' in result
        assert 'all_predictions' in result
        assert result['all_predictions']['MS'] > 90.0
