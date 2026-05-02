import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock, patch
import cinematography_tools.predict as predict_module

@patch("cinematography_tools.predict.Image")
def test_predict_image(mock_image):
    # Mock model
    mock_model = MagicMock()
    # device
    mock_param = MagicMock()
    mock_param.device = "cpu"
    mock_model.parameters.return_value = iter([mock_param])

    # Mock logits
    import torch
    # SHOT_TYPES is ['CS', 'ECS', 'FS', 'LS', 'MS']
    # We want LS which is index 3
    mock_model.return_value = torch.tensor([[-2.0, -1.0, 0.5, 10.0, 1.0]])

    # Mock transforms
    mock_tfms = MagicMock()
    mock_tfms.return_value = torch.zeros((3, 224, 224))

    # Mock Image
    mock_img = MagicMock()
    mock_image.open.return_value.convert.return_value = mock_img

    # We mock get_inference_transforms inside cinematography_tools.transforms
    with patch("cinematography_tools.transforms.get_inference_transforms", return_value=mock_tfms):
        result = predict_module.predict_image(mock_model, "fake/path.jpg")

        assert "shot_type" in result
        assert "confidence" in result
        assert "all_predictions" in result
        assert result["file"] == "fake/path.jpg"
        assert result["shot_type"] == "LS"

@patch("cinematography_tools.predict.predict_image")
@patch("cinematography_tools.predict.discover_images")
@patch("cinematography_tools.predict.ensure_directory")
def test_predict_batch(mock_ensure, mock_discover, mock_predict_image, tmp_path):
    mock_model = MagicMock()
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    mock_file1 = image_dir / "img1.jpg"
    mock_file2 = image_dir / "img2.jpg"

    mock_discover.return_value = [mock_file1, mock_file2]

    mock_predict_image.side_effect = [
        {"shot_type": "LS", "confidence": 95.0, "all_predictions": {}, "file": str(mock_file1)},
        {"shot_type": "CS", "confidence": 85.0, "all_predictions": {}, "file": str(mock_file2)}
    ]

    output_csv = tmp_path / "output.csv"

    df = predict_module.predict_batch(mock_model, image_dir, output_path=output_csv)

    assert len(df) == 2
    assert "shot-type" in df.columns
    assert df.iloc[0]["shot-type"] == "LS"
    assert df.iloc[1]["shot-type"] == "CS"
    assert df.iloc[0]["shot"] == "img1.jpg"
    assert df.iloc[1]["shot"] == "img2.jpg"

    assert mock_ensure.called
    assert output_csv.exists()
