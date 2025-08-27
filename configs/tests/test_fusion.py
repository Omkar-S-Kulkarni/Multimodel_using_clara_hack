import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd

from imaging_loader import ImagingLoader
from ehr_loader import EHRLoader
from notes_loader import NotesLoader
from labs_loader import LabsLoader

from preprocessing.imaging_processing import ImagingPreprocessor
from preprocessing.ehr_processing import EHRPreprocessor
from preprocessing.notes_processing import NotesPreprocessor
from preprocessing.labs_processing import LabsPreprocessor

from fusion.feature_fusion import FeatureFusion

def pick_single_image(img_arr: np.ndarray) -> np.ndarray:
    """
    Accepts (H,W) or (N,H,W) and returns (H,W)
    """
    if img_arr.ndim == 3:
        idx = img_arr.shape[0] // 2
        return img_arr[idx]
    return img_arr

if __name__ == "__main__":
    # ---- 1) Load raw
    # Use one guaranteed good DICOM (e.g., MRBRAIN.DCM) already in your data/dicom
    img = ImagingLoader("C:\\Users\\svks6\\multimodal_input_pipeline\\data\\dicom").load_series()
    ehr = EHRLoader("C:\\Users\\svks6\\multimodal_input_pipeline\\data\\ehr\\sample_ehr.csv").load()
    note = NotesLoader("C:\\Users\\svks6\\multimodal_input_pipeline\\data\\notes\\sample_notes.txt").load()
    labs = LabsLoader("C:\\Users\\svks6\\multimodal_input_pipeline\\data\\labs\\sample_labs.json").load()

    # ---- 2) Preprocess
    img_2d = pick_single_image(img)  # (H,W)
    img_proc = ImagingPreprocessor(target_size=(224,224)).preprocess(img_2d)  # (224,224,1)

    ehr_proc_df = EHRPreprocessor().preprocess(ehr.copy())
    # drop PatientID if present for the vector
    ehr_vec = ehr_proc_df.drop(columns=[c for c in ehr_proc_df.columns if c.lower()=="patientid"], errors="ignore").iloc[0].to_numpy()

    # For text: use original note (pretrained models expect natural language, not heavy-cleaned)
    note_for_embedding = note

    labs_vec = LabsPreprocessor().preprocess(labs)  # 1D array

    # ---- 3) Build fusion
    ehr_in_dim  = ehr_vec.shape[0] if isinstance(ehr_vec, np.ndarray) else len(ehr_vec)
    labs_in_dim = labs_vec.shape[0] if isinstance(labs_vec, np.ndarray) else len(labs_vec)

    model = FeatureFusion(ehr_in_dim=ehr_in_dim, labs_in_dim=labs_in_dim)

    # ---- 4) Forward
    fused = model(
        img_np=img_proc,        # (224,224,1)
        ehr_vec=ehr_vec,        # (E,)
        labs_vec=labs_vec,      # (L,)
        note_text=note_for_embedding
    )

    print("Fused embedding shape:", tuple(fused.shape))
    print("   Expected size:", model.fused_dim)
