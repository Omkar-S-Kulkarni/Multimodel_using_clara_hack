import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder

class EHRPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        # Fix for latest scikit-learn versions
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    def preprocess(self, df: pd.DataFrame):
        numeric_cols = ["Age"]
        categorical_cols = ["Gender", "Diagnosis"]

        # Normalize numeric
        df_num = df[numeric_cols]
        df_num_scaled = pd.DataFrame(self.scaler.fit_transform(df_num), columns=numeric_cols)

        # One-hot encode categorical
        df_cat = df[categorical_cols]
        df_cat_encoded = pd.DataFrame(
            self.encoder.fit_transform(df_cat),
            columns=self.encoder.get_feature_names_out(categorical_cols)
        )

        # Combine
        df_processed = pd.concat([df_num_scaled, df_cat_encoded], axis=1)
        return df_processed
