#!/usr/bin/env python3
"""
Simple API server for testing the Fake News Detection System
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Optional
import uvicorn
import json
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Fake News Detection API",
    description="Simple API for testing the fake news detection system",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class DetectionResponse(BaseModel):
    video_id: str
    is_fake: bool
    confidence: float
    reasoning: str
    processing_time: float
    timestamp: str

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str

# API Endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Fake News Detection API",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        version="1.0.0"
    )

@app.post("/detect", response_model=DetectionResponse)
async def detect_fake_news(file: UploadFile = File(...)):
    """Detect fake news in uploaded video"""
    try:
        # Validate file type
        if not file.content_type.startswith('video/'):
            raise HTTPException(status_code=400, detail="File must be a video")
        
        # Simulate processing (in real implementation, this would use the actual model)
        import time
        start_time = time.time()
        
        # Mock detection logic
        video_id = file.filename
        is_fake = hash(video_id) % 2 == 0  # Random for demo
        confidence = 0.75 + (hash(video_id) % 25) / 100  # Random confidence between 0.75-1.0
        reasoning = "Mock analysis: This video shows typical patterns of content verification."
        processing_time = time.time() - start_time
        
        return DetectionResponse(
            video_id=video_id,
            is_fake=bool(is_fake),
            confidence=confidence,
            reasoning=reasoning,
            processing_time=processing_time,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Detection failed: {e}")
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

@app.get("/metrics")
async def get_metrics():
    """Get system metrics"""
    return {
        "total_detections": 0,
        "fake_detections": 0,
        "real_detections": 0,
        "average_confidence": 0.0,
        "average_processing_time": 0.0
    }

if __name__ == "__main__":
    print("Starting Fake News Detection API...")
    print("API will be available at: http://localhost:8000")
    print("API documentation at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)

