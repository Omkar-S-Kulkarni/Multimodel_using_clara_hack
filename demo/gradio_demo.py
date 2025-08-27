# demo/gradio_demo.py
import gradio as gr
import requests
from PIL import Image
import io
import os

# Server URL — defaults to localhost if not set
SERVER = os.environ.get("MM_SERVER", "http://localhost:8080")

def predict_local(image, text):
    if image is None:
        return "Please upload an image and enter a short symptom."
    
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)
    
    files = {"image": ("img.png", buf, "image/png")}
    data = {"text": text}
    
    try:
        r = requests.post(f"{SERVER}/predict", files=files, data=data, timeout=30)
        r.raise_for_status()
        j = r.json()
        return f"""
## Assistive Result
**Image Caption**: {j.get('caption','(not available)')}

**Summary**:
{j.get('summary','(no summary generated)')}

---
{j.get('disclaimer','This is not medical advice — please consult a clinician.')}
"""
    except Exception as e:
        return f"Request failed: {e}"

# Example inputs
examples = [
    ["demo/examples/photo1.jpg", "I've had a sore throat and fever for 2 days."],
    ["demo/examples/photo2.jpg", "My ankle is swollen after a fall."],
    ["demo/examples/photo3.jpg", "I have a red rash on my arm, it's itchy."],
]

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        #  Multimodal Assistive Summary — Demo
        Upload a **photo** and type a **short symptom**.  
        The system returns a caption + assistive summary. *(Demo only)*
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            img = gr.Image(type="pil", label="Upload Image")
            txt = gr.Textbox(lines=2, placeholder="Type symptom or description...", label="Symptom")
            btn = gr.Button(" Get Assistive Summary", variant="primary")
        with gr.Column(scale=1):
            out = gr.Markdown()

    gr.Examples(examples=examples, inputs=[img, txt], label="Try these examples")

    btn.click(fn=predict_local, inputs=[img, txt], outputs=out)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False  # Local only, no public link
    )
