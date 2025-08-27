import numpy as np
import cv2

class ImagingPreprocessor:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size

    def preprocess(self, image_array):
        """
        Accepts a 2D or 3D NumPy array (H,W) or (N,H,W) and returns a single 2D image resized and normalized.
        """
        # If 3D (series), pick middle slice
        if image_array.ndim == 3:
            idx = image_array.shape[0] // 2
            image = image_array[idx]
        else:
            image = image_array

        # Resize to target size
        image_resized = cv2.resize(image.astype(np.float32), self.target_size)
        # Normalize to 0–1
        image_normalized = image_resized / 255.0
        return image_normalized
