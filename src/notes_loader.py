class NotesLoader:
    def __init__(self, notes_path):
        self.notes_path = notes_path

    def load(self):
        with open(self.notes_path, "r", encoding="utf-8") as f:
            return f.read()