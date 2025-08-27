import sys
import os

# Add the absolute path to the src directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from imaging_loader import ImagingLoader
from ehr_loader import EHRLoader
from notes_loader import NotesLoader
from labs_loader import LabsLoader

def test_all():
    img = ImagingLoader("C:\\Users\\svks6\\multimodal_input_pipeline\\data\\dicom").load_series()
    ehr = EHRLoader("C:\\Users\\svks6\\multimodal_input_pipeline\\data\\ehr\\sample_ehr.csv").load()
    note = NotesLoader("C:\\Users\\svks6\\multimodal_input_pipeline\\data\\notes\\sample_notes.txt").load()
    labs = LabsLoader("C:\\Users\\svks6\\multimodal_input_pipeline\\data\\labs\\sample_labs.json").load()

    print("Imaging shape:", img.shape)
    print("EHR data:", ehr.head())
    print("Clinical note:", note[:100], "...")
    print("Labs:", labs)

if __name__ == "__main__":
    test_all()