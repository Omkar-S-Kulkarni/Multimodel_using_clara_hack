import numpy as np

class LabsPreprocessor:
    def preprocess(self, labs_dict):
        """
        Convert labs dict into numeric vector for model input.
        Example keys: "Hemoglobin", "WBC", "Platelets"
        """
        values = [
            labs_dict.get("Hemoglobin", 0.0),
            labs_dict.get("WBC", 0.0),
            labs_dict.get("Platelets", 0.0)
        ]
        return np.array(values, dtype=np.float32)
