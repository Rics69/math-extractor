import os
import tempfile
import shutil
import time

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

try:
    from .model import analyze_pdf, get_training_metrics
    from .project_reference import get_project_reference
except ImportError:
    from model import analyze_pdf, get_training_metrics
    from project_reference import get_project_reference

app = FastAPI(title="Math Semantic Extractor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174", "http://localhost:3000"],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/analyze-pdf")
async def analyze_pdf_endpoint(file: UploadFile = File(...)):
    start = time.perf_counter()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = analyze_pdf(tmp_path)
        result.setdefault("metrics", {})
        result["metrics"]["inference_time_sec"] = round(time.perf_counter() - start, 4)
        result["metrics"]["filename"] = file.filename
        return result
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/api/model-metrics")
async def model_metrics_endpoint():
    return get_training_metrics()


@app.get("/api/project-reference")
async def project_reference_endpoint():
    return get_project_reference()
