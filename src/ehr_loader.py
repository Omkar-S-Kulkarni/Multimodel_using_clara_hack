import pandas
class EHRLoader:
    def __init__(self, csv_path):
        self.csv_path = csv_path

    def load(self):
        import pandas as pd
        return pd.read_csv(self.csv_path)