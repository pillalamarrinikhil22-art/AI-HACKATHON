import numpy as np
import cv2

def calculate_mean_iou(pred_mask, gt_mask, num_classes=5):
    ious = []

    for cls in range(num_classes):
        pred = (pred_mask == cls)
        gt = (gt_mask == cls)

        intersection = np.logical_and(pred, gt).sum()
        union = np.logical_or(pred, gt).sum()

        if union == 0:
            continue

        iou = intersection / union
        ious.append(iou)

    return np.mean(ious)