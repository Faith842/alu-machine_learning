#!/usr/bin/env python3
"""Performs a convolution on grayscale images with custom padding."""
import numpy as np


def convolve_grayscale_padding(images, kernel, padding):
    """
    Performs a convolution on grayscale images with custom padding.

    images: numpy.ndarray of shape (m, h, w) - multiple grayscale images
    kernel: numpy.ndarray of shape (kh, kw) - convolution kernel
    padding: tuple of (ph, pw)

    Returns: numpy.ndarray containing the convolved images
    """
    m, h, w = images.shape
    kh, kw = kernel.shape
    ph, pw = padding

    padded = np.pad(
        images,
        ((0, 0), (ph, ph), (pw, pw)),
        mode='constant',
        constant_values=0
    )

    oh = h + 2 * ph - kh + 1
    ow = w + 2 * pw - kw + 1

    convolved = np.zeros((m, oh, ow))

    for i in range(oh):
        for j in range(ow):
            patch = padded[:, i:i + kh, j:j + kw]
            convolved[:, i, j] = np.sum(patch * kernel, axis=(1, 2))

    return convolved
