import numpy as np
import pytest
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from aip304.experiment import classification_metrics, select_epoch, training_class_weights
from aip304.model import PlantClassifier, image_transform


def test_metrics_match_independent_sklearn_implementation():
    truth = [0, 0, 0, 1, 1, 2, 2, 2]
    predicted = [0, 1, 2, 1, 2, 2, 2, 0]
    result = classification_metrics(truth, predicted, ["a", "b", "c", "absent"])
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=range(4), zero_division=0)
    assert result["macro_f1"] == pytest.approx(f1.mean())
    assert result["balanced_accuracy"] == pytest.approx(recall[:3].mean())
    assert result["unsupported_class_ids"] == [3]
    np.testing.assert_array_equal(result["confusion_matrix"], confusion_matrix(truth, predicted, labels=range(4)))
    for i, row in enumerate(result["per_class"]):
        assert row["precision"] == pytest.approx(precision[i])
        assert row["recall"] == pytest.approx(recall[i])
        assert row["support"] == support[i]


def test_macro_f1_is_not_f1_of_averages():
    result = classification_metrics([0, 0, 0, 1], [0, 0, 0, 0], ["a", "b"])
    assert result["macro_f1"] == pytest.approx(3 / 7)
    assert result["accuracy"] == pytest.approx(0.75)
    assert result["balanced_accuracy"] == pytest.approx(0.5)


@pytest.mark.parametrize("truth,prediction", [([], []), ([0], [2]), ([0, 1], [0])])
def test_invalid_labels_rejected(truth, prediction):
    with pytest.raises(ValueError):
        classification_metrics(truth, prediction, ["a", "b"])


def test_weights_use_training_counts_and_reject_missing_class():
    weights = training_class_weights([0, 0, 0, 0, 1], 2)
    assert weights.mean().item() == pytest.approx(1)
    assert weights[1] / weights[0] == pytest.approx(2)
    with pytest.raises(ValueError):
        training_class_weights([0, 0], 2)


def test_checkpoint_selection_uses_macro_f1_and_earliest_tie():
    history = [{"epoch": 1, "val_macro_f1": .4, "val_accuracy": .9},
               {"epoch": 2, "val_macro_f1": .5, "val_accuracy": .6},
               {"epoch": 3, "val_macro_f1": .5, "val_accuracy": .8}]
    assert select_epoch(history)["epoch"] == 2


def test_frozen_batchnorm_does_not_update_and_cached_forward_matches():
    torch.manual_seed(42)
    model = PlantClassifier(3, fine_tune=True, pretrained=False)
    model.train()
    assert not model.backbone.bn1.training
    assert not model.backbone.layer3.training
    assert model.backbone.layer4.training
    before = model.backbone.bn1.running_mean.clone()
    x = torch.randn(2, 3, 64, 64)
    model(x).sum().backward()
    assert model.backbone.layer3[0].conv1.weight.grad is None
    assert model.backbone.layer4[0].conv1.weight.grad is not None
    assert torch.equal(before, model.backbone.bn1.running_mean)
    model.eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(x), model.classify_features(model.encode(x)))


def test_deterministic_transform_retains_complete_image():
    from PIL import Image
    image = Image.new("RGB", (100, 50), "black")
    image.putpixel((0, 0), (255, 0, 0))
    transform = image_transform(50)
    assert transform(image).shape == (3, 50, 50)
    assert torch.equal(transform(image), transform(image))
