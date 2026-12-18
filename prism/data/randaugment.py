# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# Adapted from rpmcruz/autoaugment and the FixMatch RandAugment implementation.
"""Photometric transforms for the strong SSDA view."""

import random

from PIL import ImageEnhance, ImageFilter, ImageOps


def _blur(image, _):
    radius = int(random.random() * 4.95)
    radius += int(radius % 2 == 0)
    return image.filter(ImageFilter.GaussianBlur(radius))


class RandAugment:
    """Apply one to max_operations photometric changes without moving pixels."""

    def __init__(self, max_operations=6):
        self.max_operations = max_operations
        self.operations = (
            (ImageEnhance.Contrast, 0.05, 0.95),
            (ImageEnhance.Brightness, 0.05, 0.95),
            (ImageEnhance.Contrast, 0.25, 0.95),
            (ImageOps.posterize, 4, 8),
            (ImageEnhance.Sharpness, 0.05, 0.95),
            (_blur, 0, 1),
        )

    def __call__(self, image):
        count = random.randint(1, self.max_operations)
        for operation, low, high in random.choices(self.operations, k=count):
            value = random.uniform(low, high)
            if operation is ImageOps.posterize:
                image = operation(image, int(value))
            elif operation is _blur:
                image = operation(image, value)
            else:
                image = operation(image).enhance(value)
        return image
