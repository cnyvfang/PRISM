import cv2
import math
import numpy as np
import os


from basicsr.metrics.metric_util import reorder_image, to_y_channel
from basicsr.utils.matlab_functions import imresize
from basicsr.utils.registry import METRIC_REGISTRY

@METRIC_REGISTRY.register()
def calculate_lpips(img_path, gt_path, lpips, **kwargs):
    """Calculate LPIPS.

    Args:
        img (str): Input path
        lpips (pyiqa.LPIPS): LPIPS model.

    Returns:
        float: LPIPS score.
    """
    # calculate PAQ2PIQ
    score = lpips(img_path, gt_path)
    # to numpy
    score = score.item()

    return score
