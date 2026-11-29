"""Color features shared by hog_svm.py and sift_svm.py.

Grayscale throws away the main cue separating the pink signs (stop, goal,
do not enter) from the orange wall. Two color-aware additions:
  * lab_a(img):     Lab "a" channel (green<->red/pink axis). Pink signs have
                    strong contrast against the wall here even when their
                    grayscale value matches the wall's.
  * color_hist(img): 2D hue x saturation histogram (18 x 4 = 72 values).

BlockScaler lives in this module (not in a script run as __main__) so models
pickled with joblib can be loaded from any other script.
"""
import cv2
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

HIST_BINS = (18, 4)
HIST_DIM = HIST_BINS[0] * HIST_BINS[1]


def lab_a(img):
    """Lab 'a' channel, uint8 (H, W)."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 1]


def lab_a_stretched(img):
    """Lab 'a' channel with its range stretched to 0-255 (needed for SIFT keypoints)."""
    return cv2.normalize(lab_a(img), None, 0, 255, cv2.NORM_MINMAX)


def color_hist(img):
    """L1-normalized hue x saturation histogram, float32, length HIST_DIM."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, list(HIST_BINS), [0, 180, 0, 256]).ravel()
    return (h / max(h.sum(), 1e-9)).astype(np.float32)


class BlockScaler(BaseEstimator, TransformerMixin):
    """Standardize features, then divide each block by sqrt(block size).

    A 5940-dim HOG block and a 72-dim histogram block would otherwise
    contribute to the RBF distance in proportion to their size, drowning the
    color histogram. After this step every block contributes equally.
    `dims` lists the block sizes in column order, e.g. [5940, 5940, 72].
    """

    def __init__(self, dims):
        self.dims = dims

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler().fit(X)
        self.weights_ = np.concatenate([np.full(d, 1.0 / np.sqrt(d)) for d in self.dims])
        return self

    def transform(self, X):
        return self.scaler_.transform(X) * self.weights_
