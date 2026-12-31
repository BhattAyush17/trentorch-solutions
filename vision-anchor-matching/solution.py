import numpy as np


def match_anchors(
    anchors: np.ndarray,
    gt_boxes: np.ndarray,
    pos_thresh: float,
    neg_thresh: float,
) -> np.ndarray:
    """Per-anchor assignment: gt index (>= 0), -1 for background, -2 for ignored.

    Boxes are assumed to be in (x1, y1, x2, y2) format.
    """
    num_anchors = anchors.shape[0]
    num_gt = gt_boxes.shape[0]

    assignments = np.full(num_anchors, -2, dtype=np.int64)

    if num_anchors == 0:
        return assignments
    if num_gt == 0:
        assignments[:] = -1
        return assignments

    
    inter_x1 = np.maximum(anchors[:, None, 0], gt_boxes[None, :, 0])
    inter_y1 = np.maximum(anchors[:, None, 1], gt_boxes[None, :, 1])
    inter_x2 = np.minimum(anchors[:, None, 2], gt_boxes[None, :, 2])
    inter_y2 = np.minimum(anchors[:, None, 3], gt_boxes[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    anchor_area = np.maximum(0.0, anchors[:, 2] - anchors[:, 0]) * np.maximum(
        0.0, anchors[:, 3] - anchors[:, 1]
    )
    gt_area = np.maximum(0.0, gt_boxes[:, 2] - gt_boxes[:, 0]) * np.maximum(
        0.0, gt_boxes[:, 3] - gt_boxes[:, 1]
    )

    union_area = anchor_area[:, None] + gt_area[None, :] - inter_area
    iou = np.where(union_area > 0.0, inter_area / union_area, 0.0)

    best_gt_idx = np.argmax(iou, axis=1)
    max_iou_per_anchor = iou[np.arange(num_anchors), best_gt_idx]

    
    assignments[max_iou_per_anchor < neg_thresh] = -1
    assignments[max_iou_per_anchor >= pos_thresh] = best_gt_idx[
        max_iou_per_anchor >= pos_thresh
    ]

    
    max_iou_per_gt = np.max(iou, axis=0)
   
    anchor_idx, gt_idx = np.where((iou == max_iou_per_gt[None, :]) & (max_iou_per_gt[None, :] > 0.0))
    assignments[anchor_idx] = gt_idx

    return assignments
