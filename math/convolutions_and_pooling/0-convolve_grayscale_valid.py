#!/usr/bin/env python3
"""Performs a valid convolution on grayscale images."""
import numpy as np


def convolve_grayscale_valid(images, kernel):
    """
    Performs a valid convolution on grayscale images.

    images: numpy.ndarray of shape (m, h, w) - multiple grayscale images
    kernel: numpy.ndarray of shape (kh, kw) - convolution kernel

    Returns: numpy.ndarray containing the convolved images
    """
    m, h, w = images.shape
    kh, kw = kernel.shape

    oh = h - kh + 1
    ow = w - kw + 1

    convolved = np.zeros((m, oh, ow))

    for i in range(oh):
        for j in range(ow):
            patch = images[:, i:i + kh, j:j + kw]
            convolved[:, i, j] = np.sum(patch * kernel, axis=(1, 2))

    return convolved
