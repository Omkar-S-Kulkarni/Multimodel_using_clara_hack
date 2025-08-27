import sys
import os

# Add the absolute path to the repo root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

# Import loaders
from imaging_loader import ImagingLoader
from ehr_loader import EHRLoader
from notes_loader import NotesLoader
from labs_loader import LabsLoader

# Import preprocessors
from preprocessing.imaging_processing import ImagingPreprocessor
from preprocessing.ehr_processing import EHRPreprocessor
from preprocessing.notes_processing import NotesPreprocessor
from preprocessing.labs_processing import LabsPreprocessor

def test_preprocessing():
    # Load raw data
    img_loader = ImagingLoader("C:\\Users\\svks6\\multimodal_input_pipeline\\data\\dicom")
    img = img_loader.load_series()

    ehr_loader = EHRLoader("C:\\Users\\svks6\\multimodal_input_pipeline\\data\\ehr\\sample_ehr.csv")
    ehr = ehr_loader.load()

    note_loader = NotesLoader("C:\\Users\\svks6\\multimodal_input_pipeline\\data\\notes\\sample_notes.txt")
    note = note_loader.load()

    labs_loader = LabsLoader("C:\\Users\\svks6\\multimodal_input_pipeline\\data\\labs\\sample_labs.json")
    labs = labs_loader.load()

    # Apply preprocessing
    img_proc = ImagingPreprocessor().preprocess(img)
    ehr_proc = EHRPreprocessor().preprocess(ehr)
    note_proc = NotesPreprocessor().preprocess(note)
    labs_proc = LabsPreprocessor().preprocess(labs)

    # Print results
    print(" Processed image shape:", img_proc.shape)
    print(" Processed EHR:\n", ehr_proc.head())
    print(" Processed note token IDs shape:", note_proc["input_ids"].shape)
    print(" Processed labs vector:", labs_proc)

if __name__ == "__main__":
    test_preprocessing()
