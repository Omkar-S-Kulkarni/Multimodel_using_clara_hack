#!/usr/bin/env bash
set -e
echo "Installing requirements..."
pip install -r requirements.txt
echo "Starting FastAPI server (background)..."
nohup uvicorn demo.server.app:app --host 0.0.0.0 --port 8080 > server.log 2>&1 &
sleep 3
echo "Launching Gradio UI..."
python demo/gradio_demo.py
