import torch
# New
from transformers import AutoModelForVision2Seq, AutoProcessor, pipeline

# Load high-quality multimodal model
MODEL_NAME = "Salesforce/blip2-flan-t5-xl"
processor = AutoProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForVision2Seq.from_pretrained(MODEL_NAME)

from transformers import Blip2Processor, Blip2ForConditionalGeneration
from transformers import pipeline

def create_default_pipeline():
    model_id = "Salesforce/blip2-flan-t5-xl"

    processor = Blip2Processor.from_pretrained(model_id)
    model = Blip2ForConditionalGeneration.from_pretrained(model_id, device_map="auto")

    pipe = pipeline(
        "image-to-text",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.image_processor
    )
    return pipe
