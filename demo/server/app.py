# demo/server/app.py
import io
import os
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import logging
from threading import Thread

from src.pipeline.multimodal_summarizer import create_default_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mm_server")

USE_CLARA = os.environ.get("USE_CLARA", "0") == "1"

app = FastAPI(title="Multimodal Assistive Summary (Demo)",
              description="Image + symptom -> assistive summary. NOT a medical device.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Use a flag to track if pipeline is ready
pipeline_ready = False
pipeline = None

def load_pipeline():
    global pipeline, pipeline_ready
    logger.info("Loading pipelines (this may take a minute the first time)...")
    pipeline = create_default_pipeline()
    pipeline_ready = True
    logger.info("Pipelines loaded and ready.")

# Load pipeline in a separate thread to avoid blocking startup
Thread(target=load_pipeline, daemon=True).start()

class PredictResponse(BaseModel):
    caption: str
    summary: str
    disclaimer: str = "This is not medical advice — consult a licensed clinician."

@app.post("/predict", response_model=PredictResponse)
async def predict(image: UploadFile = File(...), text: str = Form(...)):
    if not pipeline_ready:
        return PredictResponse(
            caption="",
            summary="Model is still loading. Please wait a few seconds and try again."
        )

    try:
        img_bytes = await image.read()
        pil_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        return PredictResponse(caption="", summary=f"Invalid image: {e}")

    # Run summarizer
    out = pipeline.summarize(pil_image, text)
    summary = out.get("summary", "")
    if len(summary) > 2000:
        summary = summary[:2000] + "..."

    return PredictResponse(caption=out.get("caption", ""), summary=summary)

@app.get("/health")
def health():
    return {"status": "ok", "pipeline_ready": pipeline_ready}
