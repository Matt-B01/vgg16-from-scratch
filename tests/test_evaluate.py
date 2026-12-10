import numpy as np

from vgg16.evaluate import confusion_matrix


def test_confusion_matrix():
    preds = np.array([0, 1, 1, 2, 2, 2])
    targets = np.array([0, 1, 2, 2, 2, 0])
    cm = confusion_matrix(preds, targets, num_classes=3)
    expected = np.array([
        [1, 0, 1],
        [0, 1, 0],
        [0, 1, 2],
    ])
    assert np.array_equal(cm, expected)
    assert cm.sum() == len(preds)
