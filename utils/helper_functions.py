import numpy as np

def normalize_feature(data):
    return (data - np.mean(data)) / np.std(data)