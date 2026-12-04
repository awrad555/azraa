"""Input preprocessing. Pure functions, no UI or model state."""
import io
import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import hog

N_FEATURES = 372  # 324 HOG + 3 channels x 16 bins


def load_rgb(data: bytes) -> Image.Image:
    Image.open(io.BytesIO(data)).verify()          # reject corrupt files
    return Image.open(io.BytesIO(data)).convert("RGB")


def classical_features(img: Image.Image) -> np.ndarray:
    """HOG + RGB histogram vector for Decision Tree / Random Forest."""
    arr = np.asarray(img.resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
    gray = rgb2gray(arr)
    h = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
            block_norm="L2-Hys")
    hists = []
    for c in range(3):
        counts, _ = np.histogram(arr[..., c], bins=16, range=(0.0, 1.0))
        hists.append(counts / max(counts.sum(), 1))
    vec = np.concatenate([h, *hists]).astype(np.float32)
    if vec.shape[0] != N_FEATURES:
        raise ValueError(f"Expected {N_FEATURES} features, got {vec.shape[0]}")
    return vec.reshape(1, -1)


def cnn_tensor(data: bytes) -> np.ndarray:
    """128x128 RGB tensor in [0,1] with batch axis. Normalised exactly once."""
    import tensorflow as tf
    x = tf.io.decode_image(data, channels=3, expand_animations=False)
    x = tf.image.resize(x, (128, 128))
    x = tf.cast(x, tf.float32) / 255.0
    return tf.expand_dims(x, 0).numpy()
