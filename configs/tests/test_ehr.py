import sys
import os

# Add the absolute path to the src directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from ehr_loader import EHRLoader

if __name__ == "__main__":
    ehr_loader = EHRLoader("data/ehr/sample_ehr.csv")
    df = ehr_loader.load()
    print("Loaded EHR data:")
    print(df.head())