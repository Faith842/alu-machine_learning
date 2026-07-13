#!/usr/bin/env python3
"""Performs a convolution on images using multiple kernels."""
import numpy as np


def convolve(images, kernels, padding='same', stride=(1, 1)):
    """
    Performs a convolution on images using multiple kernels.

    images: numpy.ndarray of shape (m, h, w, c) - multiple images
    kernels: numpy.ndarray of shape (kh, kw, c, nc) - convolution kernels
    padding: 'same', 'valid', or a tuple of (ph, pw)
    stride: tuple of (sh, sw)

    Returns: numpy.ndarray containing the convolved images
    """
    m, h, w, c = images.shape
    kh, kw, kc, nc = kernels.shape
    sh, sw = stride

    if padding == 'same':
        ph = int(((h - 1) * sh + kh - h) / 2) + 1
        pw = int(((w - 1) * sw + kw - w) / 2) + 1
    elif padding == 'valid':
        ph, pw = 0, 0
    else:
        ph, pw = padding

    padded = np.pad(
        images,
        ((0, 0), (ph, ph), (pw, pw), (0, 0)),
        mode='constant',
        constant_values=0
    )

    oh = (h + 2 * ph - kh) // sh + 1
    ow = (w + 2 * pw - kw) // sw + 1

    convolved = np.zeros((m, oh, ow, nc))

    for i in range(oh):
        for j in range(ow):
            patch = padded[:, i * sh:i * sh + kh, j * sw:j * sw + kw, :]
            for k in range(nc):
                kernel = kernels[:, :, :, k]
                convolved[:, i, j, k] = np.sum(
                    patch * kernel, axis=(1, 2, 3)
                )

    return convolved
