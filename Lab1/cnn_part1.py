import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from datasets import load_dataset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ==========================================
# PART 1: NumPy Convolution & Max-Pooling From Scratch
# ==========================================
def conv2d_numpy(input_mat, kernel, stride=1, padding=0):
    """
    Applies single-channel 2D convolution over a 2D matrix.
    Formula: O = floor((W - K + 2P)/S) + 1
    """
    if padding > 0:
        input_mat = np.pad(input_mat, ((padding, padding), (padding, padding)), mode='constant')
    
    h_in, w_in = input_mat.shape
    k_h, k_w = kernel.shape
    h_out = ((h_in - k_h) // stride) + 1
    w_out = ((w_in - k_w) // stride) + 1
    
    output = np.zeros((h_out, w_out))
    for i in range(h_out):
        for j in range(w_out):
            region = input_mat[i*stride : i*stride + k_h, j*stride : j*stride + k_w]
            output[i, j] = np.sum(region * kernel)
            
    return output

def maxpool2d_numpy(input_mat, pool_size=2, stride=2):
    """
    Applies 2D max pooling over a 2D matrix.
    """
    h_in, w_in = input_mat.shape
    h_out = ((h_in - pool_size) // stride) + 1
    w_out = ((w_in - pool_size) // stride) + 1
    
    output = np.zeros((h_out, w_out))
    for i in range(h_out):
        for j in range(w_out):
            region = input_mat[i*stride : i*stride + pool_size, j*stride : j*stride + pool_size]
            output[i, j] = np.max(region)
