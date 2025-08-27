import json

class LabsLoader:
    def __init__(self, json_path):
        self.json_path = json_path

    def load(self):
        with open(self.json_path, "r") as f:
            return json.load(f)