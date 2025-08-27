#!/usr/bin/env bash
python - <<'PY'
from transformers import pipeline
print("Downloading BLIP image-captioning model...")
pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
print("Downloading Flan-T5 small model...")
pipeline("text2text-generation", model="google/flan-t5-small")
print("Done.")
PY
