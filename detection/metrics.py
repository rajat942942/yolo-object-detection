"""Dependency-free bounding-box geometry for [x1, y1, x2, y2] boxes."""


def intersection_over_union(box_a: list[float], box_b: list[float]) -> float:
    if len(box_a) != 4 or len(box_b) != 4:
        raise ValueError("Each box must contain four coordinates")
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        raise ValueError("Boxes must have positive width and height")
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return intersection / (area_a + area_b - intersection)


def mean_iou(pairs: list[tuple[list[float], list[float]]]) -> float:
    if not pairs:
        raise ValueError("At least one ground-truth/prediction pair is required")
    return sum(intersection_over_union(truth, predicted) for truth, predicted in pairs) / len(pairs)
