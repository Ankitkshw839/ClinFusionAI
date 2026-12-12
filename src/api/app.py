"""
FastAPI Server for ClinFusion AI.
Supports multi-backbone selection: Swin-Tiny, DenseNet121, ResNet50, EfficientNet-B0.
"""

import os
import sys
import shutil
import time
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

sys.path.append(r"D:\ClinFusionAI")
from src.api.pipeline import ClinFusionBackendPipeline

# Global pipeline instance
ai_pipeline = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle manager for FastAPI.
    Loads models globally on startup to prevent VRAM duplication.
    """
    global ai_pipeline
    print("\nStarting ClinFusion AI Backend...")
    # Load default model (Swin-Tiny)
    ai_pipeline = ClinFusionBackendPipeline()
    print("Backend ready to receive requests.\n")
    yield
    # Cleanup on shutdown
    print("\nShutting down backend. Releasing VRAM...")
    ai_pipeline = None


app = FastAPI(
    title="ClinFusion AI API",
    description="FastAPI Backend for Chest X-Ray AI Analysis with Multi-Architecture Decision Support",
    version="2.0.0",
    lifespan=lifespan
)

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static directory for XAI image serving
app.mount("/static", StaticFiles(directory=r"D:\ClinFusionAI\outputs\api_static"), name="static")


@app.get("/models")
async def get_available_models():
    """Returns available vision backbones and current active model."""
    if ai_pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return {
        "active_model": ai_pipeline.model_name,
        "active_display_name": ai_pipeline.MODEL_DISPLAY_NAMES.get(ai_pipeline.model_name, ai_pipeline.model_name),
        "available_models": [
            {
                "id": "swin_tiny_patch4_window7_224",
                "alias": "swin_tiny",
                "name": "Swin-Tiny",
                "type": "Hierarchical Vision Transformer",
                "params": "27.52M",
                "embedding_dim": 768,
                "latency_b1": "12.4 ms",
                "is_active": ai_pipeline.model_name == "swin_tiny_patch4_window7_224"
            },
            {
                "id": "densenet121",
                "alias": "densenet121",
                "name": "DenseNet121",
                "type": "Densely Connected CNN",
                "params": "6.96M",
                "embedding_dim": 1024,
                "latency_b1": "19.8 ms",
                "is_active": ai_pipeline.model_name == "densenet121"
            },
            {
                "id": "resnet50",
                "alias": "resnet50",
                "name": "ResNet50",
                "type": "Deep Residual Network",
                "params": "23.51M",
                "embedding_dim": 2048,
                "latency_b1": "6.4 ms",
                "is_active": ai_pipeline.model_name == "resnet50"
            },
            {
                "id": "efficientnet_b0",
                "alias": "efficientnet_b0",
                "name": "EfficientNet-B0",
                "type": "Compound Scaled Mobile CNN",
                "params": "4.01M",
                "embedding_dim": 1280,
                "latency_b1": "3.8 ms",
                "is_active": ai_pipeline.model_name == "efficientnet_b0"
            }
        ],
        "disclaimer": "ClinFusionAI is an experimental clinical decision support system. It cannot replace professional radiologist judgment."
    }


@app.post("/switch_model")
async def switch_model(model: str = Query(..., description="Target model: swin_tiny, densenet121, resnet50, or efficientnet_b0")):
    """Dynamically switch the active classification backbone."""
    if ai_pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    try:
        res = ai_pipeline.set_backbone(model)
        return {"status": "success", "result": res}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to switch model: {str(e)}")


@app.post("/analyze")
async def analyze_chest_xray(
    file: UploadFile = File(...),
    model: Optional[str] = Form(None)
):
    """
    Analyzes an uploaded Chest X-ray image through the full AI pipeline.
    Optionally accepts a target backbone ('swin_tiny', 'densenet121', 'resnet50', 'efficientnet_b0').
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    # 1. Save uploaded file temporarily
    upload_dir = r"D:\ClinFusionAI\outputs\api_uploads"
    static_dir = r"D:\ClinFusionAI\outputs\api_static"
    os.makedirs(upload_dir, exist_ok=True)
    
    file_path = os.path.join(upload_dir, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # 2. Process through unified AI pipeline
    start_time = time.time()
    try:
        results = ai_pipeline.process_image(file_path, save_dir=static_dir, backbone=model)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI Processing Error: {str(e)}")
    
    process_time = time.time() - start_time
    results['processing_time_sec'] = round(process_time, 2)

    return {"status": "success", "data": results}


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": ai_pipeline is not None,
        "active_backbone": getattr(ai_pipeline, "model_name", "uninitialized"),
        "disclaimer": "ClinFusionAI is an experimental clinical decision support system and cannot replace radiologist judgment."
    }
