import os
import pydicom
import numpy as np
import matplotlib.pyplot as plt



class ImagingLoader:
    def __init__(self, dicom_dir):
        """
        dicom_dir: path to folder with DICOM files
        """
        self.dicom_dir = dicom_dir

    def load_series(self):
        slices = []
        target_shape = (512, 512)  # Set your desired shape here

        for filename in os.listdir(self.dicom_dir):
            filepath = os.path.join(self.dicom_dir, filename)
            if os.path.isfile(filepath):
                try:
                    ds = pydicom.dcmread(filepath)
                    arr = ds.pixel_array
                    print(f"{filename}: {arr.shape}")
                    if arr.shape == target_shape:
                        slices.append(arr)
                    else:
                        print(f"Skipping {filename}: shape {arr.shape} does not match {target_shape}")
                except Exception as e:
                    print(f"Skipping {filename}: {e}")

        if not slices:
            raise RuntimeError(f"No DICOM files with shape {target_shape} found in directory: {self.dicom_dir}")
        volume = np.stack(slices, axis=0)
        return volume

    def visualize_slice(self, volume, slice_idx=0):
        """
        Show one slice from the volume.
        """
        plt.imshow(volume[slice_idx], cmap='gray')
        plt.title(f"Slice {slice_idx}")
        plt.axis("off")
        plt.show()
