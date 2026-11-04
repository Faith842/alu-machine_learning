#!/usr/bin/env python3
"""Performs pooling on images."""
import numpy as np


def pool(images, kernel_shape, stride, mode='max'):
    """
    Performs pooling on images.

    images: numpy.ndarray of shape (m, h, w, c) - multiple images
    kernel_shape: tuple of (kh, kw) - pooling kernel shape
    stride: tuple of (sh, sw)
    mode: 'max' for max pooling, 'avg' for average pooling

    Returns: numpy.ndarray containing the pooled images
    """
    m, h, w, c = images.shape
    kh, kw = kernel_shape
    sh, sw = stride

    oh = (h - kh) // sh + 1
    ow = (w - kw) // sw + 1

    pooled = np.zeros((m, oh, ow, c))

    for i in range(oh):
        for j in range(ow):
            patch = images[:, i * sh:i * sh + kh, j * sw:j * sw + kw, :]
            if mode == 'max':
                pooled[:, i, j, :] = np.max(patch, axis=(1, 2))
            elif mode == 'avg':
                pooled[:, i, j, :] = np.mean(patch, axis=(1, 2))

    return pooled
