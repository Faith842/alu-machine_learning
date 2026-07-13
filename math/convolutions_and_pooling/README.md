# Convolutions and Pooling

This project is part of the Mathematics for Machine Learning curriculum. It
covers the fundamentals of convolutional operations and pooling, which are
the building blocks of Convolutional Neural Networks (CNNs). All tasks are
implemented from scratch using only `numpy`, without relying on
`np.convolve` or any deep learning framework.

## Learning Objectives

By the end of this project, you should be able to explain:

- What a convolution is
- What max pooling and average pooling are
- What a kernel/filter is
- What padding is, and the difference between "same" and "valid" padding
- What a stride is
- What channels are
- How to perform a convolution over an image
- How to perform max/average pooling over an image

## Requirements

- Editors: `vi`, `vim`, `emacs`
- Ubuntu 16.04 LTS, Python 3.5, numpy 1.15
- Every file starts with `#!/usr/bin/env python3` and ends with a newline
- Code follows `pycodestyle` (version 2.5)
- All modules, classes, and functions are documented
- Only `numpy` and `from math import ceil, floor` may be imported
- `np.convolve` is not allowed
- Files must be executable (`chmod +x`)

## Files

| File | Description |
|---|---|
| `0-convolve_grayscale_valid.py` | Valid convolution on grayscale images |
| `1-convolve_grayscale_same.py` | Same convolution on grayscale images |
| `2-convolve_grayscale_padding.py` | Convolution on grayscale images with custom padding |
| `3-convolve_grayscale.py` | Convolution on grayscale images with padding and stride |
| `4-convolve_channels.py` | Convolution on images with multiple channels |
| `5-convolve.py` | Convolution on images using multiple kernels |
| `6-pool.py` | Max/average pooling on images |

## Usage

Each task can be tested with its corresponding `*-main.py` file, e.g.:

```bash
./0-main.py
```

This loads a dataset (MNIST for grayscale tasks, animals for
channel/pooling tasks), applies the function, prints the resulting shape,
and displays the original and transformed images using `matplotlib`.

## Author

Holberton School / ALU Machine Learning curriculum
