import pytest

from detection.metrics import intersection_over_union, mean_iou


def test_identical_boxes_have_full_overlap():
    assert intersection_over_union([0, 0, 10, 10], [0, 0, 10, 10]) == 1


def test_disjoint_boxes_have_zero_overlap():
    assert intersection_over_union([0, 0, 1, 1], [2, 2, 3, 3]) == 0


def test_rejects_invalid_boxes_and_empty_evaluation():
    with pytest.raises(ValueError):
        intersection_over_union([0, 0, 0, 2], [0, 0, 1, 1])
    with pytest.raises(ValueError):
        mean_iou([])
