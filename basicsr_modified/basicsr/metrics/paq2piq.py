import cv2
import math
import numpy as np
import os


from basicsr.metrics.metric_util import reorder_image, to_y_channel
from basicsr.utils.matlab_functions import imresize
from basicsr.utils.registry import METRIC_REGISTRY

@METRIC_REGISTRY.register()
def calculate_paq2piq(img_path, paq2piq, **kwargs):
    """Calculate PAQ2PIQ.

    Args:
        img (str): Input path
        paq2piq (pyiqa.PAQ2PIQ): PAQ2PIQ model.

    Returns:
    """

    # calculate PAQ2PIQ
    score = paq2piq(img_path)
    # to numpy
    score = score.item()

    return score
