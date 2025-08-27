import sys
import os

# Add the absolute path to the src directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from imaging_loader import ImagingLoader

if __name__ == "__main__":
    dicom_dir = "./data/dicom"   # 👈 use your dicom folder here
    loader = ImagingLoader(dicom_dir)
    volume = loader.load_series()

    print(" Loaded volume shape:", volume.shape)
    loader.visualize_slice(volume, slice_idx=0)