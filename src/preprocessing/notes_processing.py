from transformers import AutoTokenizer

class NotesPreprocessor:
    def __init__(self, model_name="distilbert-base-uncased"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def preprocess(self, text: str):
        """
        Tokenize clinical notes into model-ready input IDs + attention masks
        """
        tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        return tokens
