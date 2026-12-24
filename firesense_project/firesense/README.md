# FireSense AI
pip install -r requirements.txt
python app.py                         # webcam   (SOURCE=video.mp4 for a file / rtsp:// URL)
Upload an image/video from the dashboard, or set SOURCE=file.mp4.
Open http://localhost:5000 and click "Enable alert sound".

LLM advice (optional):
  export ANTHROPIC_API_KEY=sk-ant-...            # Claude
  LLM_PROVIDER=ollama OLLAMA_MODEL=llama3.2      # free local model
  (no key -> built-in safety playbook)
Real smoke detection: train YOLO on D-Fire -> weights/fire_smoke.pt
