# SETUP:
# 1. pip install -r requirements.txt
# 2. cd models && python download_cedar.py (downloads CEDAR dataset)
# 3. cd models && python train_signet.py (trains SigNet, saves weights - takes ~20 min on GPU)
#    OR: download pre-trained weights and place at models/signet_weights.pth
# 4. cd backend && uvicorn main:app --reload --port 8000
# 5. Open index.html directly in browser (no server needed for frontend)
# 6. Upload reference signatures first, then analyse documents

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import os
import shutil
import cv2
import numpy as np
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager

from preprocess import preprocess_image
from region_detector import detect_regions
from ocr import extract_text, load_ocr_model
from verify import verify_signature

# Ensure upload directories exist
DOCS_DIR = "uploads/documents"
REFS_DIR = "uploads/references"
os.makedirs(DOCS_DIR, exist_ok=True)
os.makedirs(REFS_DIR, exist_ok=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models at startup
    load_ocr_model()
    # verify_signature handles its own caching or we could load it here.
    yield

app = FastAPI(lifespan=lifespan)

# Enable CORS for all origins (no frontend build step, running from file:// or localhost)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=".."), name="static")

@app.get("/")
async def root():
    return FileResponse("../index.html")

@app.get("/style.css")
async def style():
    return FileResponse("../style.css")

@app.get("/app.js")
async def js():
    return FileResponse("../app.js")

@app.post("/analyse")
async def analyse(document: UploadFile = File(...)):
    if not document.content_type.startswith("image/") and document.content_type != "application/pdf":
        raise HTTPException(status_code=422, detail="Invalid file type. Must be image or pdf.")
    
    file_path = os.path.join(DOCS_DIR, document.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(document.file, buffer)
        
    try:
        # Preprocessing
        clean_img = preprocess_image(file_path)
        
        # Region Detection
        regions = detect_regions(clean_img)
        text_crop = regions.get("text_crop")
        sig_crop = regions.get("sig_crop")
        sig_bbox = regions.get("sig_bbox")
        
        # OCR
        extracted_text = ""
        if text_crop is not None:
            extracted_text = extract_text(text_crop)
            
        # Signature Verification
        if sig_crop is not None:
            verification_result = verify_signature(sig_crop, REFS_DIR)
        else:
            verification_result = {"verdict": "No references loaded", "confidence": 0, "matched_ref": "", "all_scores": []}
            
        return {
            "extracted_text": extracted_text,
            "verdict": verification_result.get("verdict"),
            "confidence": verification_result.get("confidence"),
            "matched_ref": verification_result.get("matched_ref"),
            "all_scores": verification_result.get("all_scores", []),
            "sig_bbox": sig_bbox
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/references")
async def add_reference(file: UploadFile = File(...), name: str = Form(...)):
    if not file.content_type in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=422, detail="Invalid file type. Only JPEG/PNG allowed.")
        
    file_path = os.path.join(REFS_DIR, f"{name}.png")
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    total_refs = len(os.listdir(REFS_DIR))
    return {"success": True, "name": name, "total": total_refs}

@app.delete("/references/{name}")
async def delete_reference(name: str):
    file_path = os.path.join(REFS_DIR, f"{name}.png")
    if os.path.exists(file_path):
        os.remove(file_path)
        return {"success": True}
    raise HTTPException(status_code=404, detail="Reference not found")

@app.get("/references")
async def list_references():
    files = [f.replace(".png", "") for f in os.listdir(REFS_DIR) if f.endswith(".png")]
    return {"references": files}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=3000, reload=True)
