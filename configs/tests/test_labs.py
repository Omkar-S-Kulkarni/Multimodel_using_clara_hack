import sys
import os

# Add the absolute path to the src directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from labs_loader import LabsLoader

if __name__ == "__main__":
    labs_loader = LabsLoader("data/labs/sample_labs.json")
    labs = labs_loader.load()
    print("Loaded Lab Reports:")
    print(labs)