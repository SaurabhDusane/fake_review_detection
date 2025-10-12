"""
FastAPI Application for Fake News Video Detection System
Containerized API with AWS deployment support
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Union
import uvicorn
import asyncio
import logging
import os
import tempfile
import shutil
from datetime import datetime
import json
import redis
import sqlalchemy
from sqlalchemy import create_engine, Column, String, Float, DateTime, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
import uuid
from contextlib import asynccontextmanager
import aiofiles
import httpx
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from prometheus_client import CollectorRegistry, REGISTRY
import time

# Import our custom modules
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.detector import FakeNewsDetector, DetectionResult
from models.retrieval import VideoRetrievalSystem, SearchResult

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter('api_requests_total', 'Total API requests', ['method', 'endpoint'])
REQUEST_DURATION = Histogram('api_request_duration_seconds', 'API request duration', ['method', 'endpoint'])
DETECTION_COUNT = Counter('detections_total', 'Total detections performed', ['result'])
MODEL_INFERENCE_TIME = Histogram('model_inference_seconds', 'Model inference time')

# Database setup
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./fake_news_api.db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class DetectionRecord(Base):
    __tablename__ = "detections"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    video_id = Column(String, nullable=False)
    is_fake = Column(Boolean, nullable=False)
    confidence = Column(Float, nullable=False)
    reasoning = Column(Text)
    features = Column(Text)  # JSON string
    timestamp = Column(DateTime, default=datetime.utcnow)
    processing_time = Column(Float)
    model_version = Column(String)

# Create tables
Base.metadata.create_all(bind=engine)

# Redis setup
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
redis_client = redis.from_url(REDIS_URL, decode_responses=True)

# Global variables for models
detector = None
retrieval_system = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global detector, retrieval_system
    
    logger.info("Starting up Fake News Detection API...")
    
    # Initialize models
    try:
        detector = FakeNewsDetector()
        retrieval_system = VideoRetrievalSystem()
        logger.info("Models initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize models: {e}")
        raise
    
    yield
    
    logger.info("Shutting down Fake News Detection API...")

# Create FastAPI app
app = FastAPI(
    title="Fake News Video Detection API",
    description="Advanced multi-modal LLM-powered fake news video detection system",
    version="1.0.0",
    lifespan=lifespan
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
class DetectionRequest(BaseModel):
    video_url: Optional[str] = None
    metadata: Optional[Dict] = None
    include_similar_videos: bool = False
    similarity_threshold: float = 0.7

class DetectionResponse(BaseModel):
    detection_id: str
    video_id: str
    is_fake: bool
    confidence: float
    reasoning: str
    features: Dict[str, float]
    processing_time: float
    timestamp: str
    model_version: str
    similar_videos: Optional[List[Dict]] = None

class BatchDetectionRequest(BaseModel):
    video_urls: List[str]
    metadata: Optional[List[Dict]] = None
    include_similar_videos: bool = False

class BatchDetectionResponse(BaseModel):
    batch_id: str
    results: List[DetectionResponse]
    total_processed: int
    total_fake: int
    processing_time: float

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    model_status: str
    database_status: str
    redis_status: str
    version: str

class MetricsResponse(BaseModel):
    total_detections: int
    fake_detections: int
    real_detections: int
    average_confidence: float
    average_processing_time: float
    model_accuracy: Optional[float] = None

# Dependency functions
def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_redis():
    """Get Redis client"""
    return redis_client

# Utility functions
async def save_uploaded_file(upload_file: UploadFile) -> str:
    """Save uploaded file to temporary location"""
    temp_dir = tempfile.mkdtemp()
    file_path = os.path.join(temp_dir, upload_file.filename)
    
    async with aiofiles.open(file_path, 'wb') as f:
        content = await upload_file.read()
        await f.write(content)
    
    return file_path

def cleanup_temp_file(file_path: str):
    """Clean up temporary file"""
    try:
        os.remove(file_path)
        os.rmdir(os.path.dirname(file_path))
    except Exception as e:
        logger.warning(f"Failed to cleanup temp file {file_path}: {e}")

async def process_video_detection(video_path: str, metadata: Dict = None, 
                                include_similar: bool = False) -> DetectionResponse:
    """Process video detection"""
    start_time = time.time()
    
    try:
        # Run detection
        result = detector.detect_fake_news(video_path, metadata)
        
        # Get similar videos if requested
        similar_videos = None
        if include_similar and retrieval_system:
            try:
                search_results = retrieval_system.search_similar_videos(video_path, k=5)
                similar_videos = [
                    {
                        "video_id": r.video_id,
                        "similarity_score": r.similarity_score,
                        "metadata": r.metadata
                    }
                    for r in search_results
                ]
            except Exception as e:
                logger.warning(f"Failed to get similar videos: {e}")
        
        processing_time = time.time() - start_time
        
        return DetectionResponse(
            detection_id=str(uuid.uuid4()),
            video_id=result.video_id,
            is_fake=result.is_fake,
            confidence=result.confidence,
            reasoning=result.reasoning,
            features=result.features,
            processing_time=processing_time,
            timestamp=result.timestamp,
            model_version=result.model_version,
            similar_videos=similar_videos
        )
        
    except Exception as e:
        logger.error(f"Detection failed: {e}")
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

# API Endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Fake News Video Detection API",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    # Check model status
    model_status = "healthy" if detector is not None else "unhealthy"
    
    # Check database status
    try:
        db = SessionLocal()
        db.execute("SELECT 1")
        db.close()
        database_status = "healthy"
    except Exception:
        database_status = "unhealthy"
    
    # Check Redis status
    try:
        redis_client.ping()
        redis_status = "healthy"
    except Exception:
        redis_status = "unhealthy"
    
    overall_status = "healthy" if all([
        model_status == "healthy",
        database_status == "healthy",
        redis_status == "healthy"
    ]) else "unhealthy"
    
    return HealthResponse(
        status=overall_status,
        timestamp=datetime.utcnow().isoformat(),
        model_status=model_status,
        database_status=database_status,
        redis_status=redis_status,
        version="1.0.0"
    )

@app.post("/detect", response_model=DetectionResponse)
async def detect_fake_news(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    metadata: Optional[str] = None,
    include_similar_videos: bool = False,
    db: Session = Depends(get_db)
):
    """Detect fake news in uploaded video"""
    REQUEST_COUNT.labels(method="POST", endpoint="/detect").inc()
    
    with REQUEST_DURATION.labels(method="POST", endpoint="/detect").time():
        try:
            # Validate file type
            if not file.content_type.startswith('video/'):
                raise HTTPException(status_code=400, detail="File must be a video")
            
            # Save uploaded file
            video_path = await save_uploaded_file(file)
            
            # Parse metadata
            parsed_metadata = None
            if metadata:
                try:
                    parsed_metadata = json.loads(metadata)
                except json.JSONDecodeError:
                    raise HTTPException(status_code=400, detail="Invalid metadata JSON")
            
            # Process detection
            result = await process_video_detection(
                video_path, 
                parsed_metadata, 
                include_similar_videos
            )
            
            # Save to database
            detection_record = DetectionRecord(
                video_id=result.video_id,
                is_fake=result.is_fake,
                confidence=result.confidence,
                reasoning=result.reasoning,
                features=json.dumps(result.features),
                processing_time=result.processing_time,
                model_version=result.model_version
            )
            db.add(detection_record)
            db.commit()
            
            # Update metrics
            DETECTION_COUNT.labels(result="fake" if result.is_fake else "real").inc()
            MODEL_INFERENCE_TIME.observe(result.processing_time)
            
            # Schedule cleanup
            background_tasks.add_task(cleanup_temp_file, video_path)
            
            return result
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Unexpected error in detection: {e}")
            raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/detect-url", response_model=DetectionResponse)
async def detect_fake_news_url(
    request: DetectionRequest,
    db: Session = Depends(get_db)
):
    """Detect fake news from video URL"""
    REQUEST_COUNT.labels(method="POST", endpoint="/detect-url").inc()
    
    with REQUEST_DURATION.labels(method="POST", endpoint="/detect-url").time():
        try:
            if not request.video_url:
                raise HTTPException(status_code=400, detail="video_url is required")
            
            # Download video from URL
            async with httpx.AsyncClient() as client:
                response = await client.get(request.video_url)
                response.raise_for_status()
                
                # Save to temporary file
                temp_dir = tempfile.mkdtemp()
                video_path = os.path.join(temp_dir, "video.mp4")
                
                async with aiofiles.open(video_path, 'wb') as f:
                    await f.write(response.content)
            
            # Process detection
            result = await process_video_detection(
                video_path,
                request.metadata,
                request.include_similar_videos
            )
            
            # Save to database
            detection_record = DetectionRecord(
                video_id=result.video_id,
                is_fake=result.is_fake,
                confidence=result.confidence,
                reasoning=result.reasoning,
                features=json.dumps(result.features),
                processing_time=result.processing_time,
                model_version=result.model_version
            )
            db.add(detection_record)
            db.commit()
            
            # Update metrics
            DETECTION_COUNT.labels(result="fake" if result.is_fake else "real").inc()
            MODEL_INFERENCE_TIME.observe(result.processing_time)
            
            # Cleanup
            cleanup_temp_file(video_path)
            
            return result
            
        except httpx.HTTPError as e:
            raise HTTPException(status_code=400, detail=f"Failed to download video: {str(e)}")
        except Exception as e:
            logger.error(f"Unexpected error in URL detection: {e}")
            raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/detect-batch", response_model=BatchDetectionResponse)
async def detect_fake_news_batch(
    request: BatchDetectionRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Batch detection for multiple videos"""
    REQUEST_COUNT.labels(method="POST", endpoint="/detect-batch").inc()
    
    with REQUEST_DURATION.labels(method="POST", endpoint="/detect-batch").time():
        batch_id = str(uuid.uuid4())
        start_time = time.time()
        results = []
        
        try:
            for i, video_url in enumerate(request.video_urls):
                try:
                    # Download video
                    async with httpx.AsyncClient() as client:
                        response = await client.get(video_url)
                        response.raise_for_status()
                        
                        temp_dir = tempfile.mkdtemp()
                        video_path = os.path.join(temp_dir, f"video_{i}.mp4")
                        
                        async with aiofiles.open(video_path, 'wb') as f:
                            await f.write(response.content)
                    
                    # Get metadata for this video
                    metadata = None
                    if request.metadata and i < len(request.metadata):
                        metadata = request.metadata[i]
                    
                    # Process detection
                    result = await process_video_detection(
                        video_path,
                        metadata,
                        request.include_similar_videos
                    )
                    results.append(result)
                    
                    # Save to database
                    detection_record = DetectionRecord(
                        video_id=result.video_id,
                        is_fake=result.is_fake,
                        confidence=result.confidence,
                        reasoning=result.reasoning,
                        features=json.dumps(result.features),
                        processing_time=result.processing_time,
                        model_version=result.model_version
                    )
                    db.add(detection_record)
                    
                    # Schedule cleanup
                    background_tasks.add_task(cleanup_temp_file, video_path)
                    
                except Exception as e:
                    logger.error(f"Failed to process video {video_url}: {e}")
                    # Add error result
                    results.append(DetectionResponse(
                        detection_id=str(uuid.uuid4()),
                        video_id=f"error_{i}",
                        is_fake=False,
                        confidence=0.0,
                        reasoning=f"Processing failed: {str(e)}",
                        features={},
                        processing_time=0.0,
                        timestamp=datetime.utcnow().isoformat(),
                        model_version="1.0.0"
                    ))
            
            db.commit()
            
            # Calculate batch statistics
            total_processed = len(results)
            total_fake = sum(1 for r in results if r.is_fake)
            processing_time = time.time() - start_time
            
            # Update metrics
            for result in results:
                if result.video_id.startswith("error_"):
                    continue
                DETECTION_COUNT.labels(result="fake" if result.is_fake else "real").inc()
                MODEL_INFERENCE_TIME.observe(result.processing_time)
            
            return BatchDetectionResponse(
                batch_id=batch_id,
                results=results,
                total_processed=total_processed,
                total_fake=total_fake,
                processing_time=processing_time
            )
            
        except Exception as e:
            logger.error(f"Batch processing failed: {e}")
            raise HTTPException(status_code=500, detail="Batch processing failed")

@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics(db: Session = Depends(get_db)):
    """Get system metrics"""
    try:
        # Get detection statistics from database
        total_detections = db.query(DetectionRecord).count()
        fake_detections = db.query(DetectionRecord).filter(DetectionRecord.is_fake == True).count()
        real_detections = total_detections - fake_detections
        
        # Calculate averages
        avg_confidence = db.query(sqlalchemy.func.avg(DetectionRecord.confidence)).scalar() or 0.0
        avg_processing_time = db.query(sqlalchemy.func.avg(DetectionRecord.processing_time)).scalar() or 0.0
        
        return MetricsResponse(
            total_detections=total_detections,
            fake_detections=fake_detections,
            real_detections=real_detections,
            average_confidence=float(avg_confidence),
            average_processing_time=float(avg_processing_time)
        )
        
    except Exception as e:
        logger.error(f"Failed to get metrics: {e}")
        raise HTTPException(status_code=500, detail="Failed to get metrics")

@app.get("/metrics/prometheus")
async def prometheus_metrics():
    """Prometheus metrics endpoint"""
    return StreamingResponse(
        generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST
    )

@app.get("/detections/{detection_id}", response_model=DetectionResponse)
async def get_detection(detection_id: str, db: Session = Depends(get_db)):
    """Get detection result by ID"""
    detection = db.query(DetectionRecord).filter(DetectionRecord.id == detection_id).first()
    
    if not detection:
        raise HTTPException(status_code=404, detail="Detection not found")
    
    return DetectionResponse(
        detection_id=detection.id,
        video_id=detection.video_id,
        is_fake=detection.is_fake,
        confidence=detection.confidence,
        reasoning=detection.reasoning,
        features=json.loads(detection.features) if detection.features else {},
        processing_time=detection.processing_time,
        timestamp=detection.timestamp.isoformat(),
        model_version=detection.model_version
    )

@app.get("/detections", response_model=List[DetectionResponse])
async def list_detections(
    skip: int = 0,
    limit: int = 100,
    fake_only: bool = False,
    db: Session = Depends(get_db)
):
    """List detection results"""
    query = db.query(DetectionRecord)
    
    if fake_only:
        query = query.filter(DetectionRecord.is_fake == True)
    
    detections = query.offset(skip).limit(limit).all()
    
    return [
        DetectionResponse(
            detection_id=d.id,
            video_id=d.video_id,
            is_fake=d.is_fake,
            confidence=d.confidence,
            reasoning=d.reasoning,
            features=json.loads(d.features) if d.features else {},
            processing_time=d.processing_time,
            timestamp=d.timestamp.isoformat(),
            model_version=d.model_version
        )
        for d in detections
    ]

@app.post("/similar-videos")
async def find_similar_videos(
    file: UploadFile = File(...),
    k: int = 10,
    threshold: float = 0.7
):
    """Find similar videos using retrieval system"""
    try:
        if not retrieval_system:
            raise HTTPException(status_code=503, detail="Retrieval system not available")
        
        # Save uploaded file
        video_path = await save_uploaded_file(file)
        
        # Search for similar videos
        results = retrieval_system.search_similar_videos(video_path, k=k)
        
        # Filter by threshold
        filtered_results = [r for r in results if r.similarity_score >= threshold]
        
        # Cleanup
        cleanup_temp_file(video_path)
        
        return {
            "query_video": file.filename,
            "similar_videos": [
                {
                    "video_id": r.video_id,
                    "similarity_score": r.similarity_score,
                    "metadata": r.metadata
                }
                for r in filtered_results
            ],
            "total_found": len(filtered_results)
        }
        
    except Exception as e:
        logger.error(f"Similar video search failed: {e}")
        raise HTTPException(status_code=500, detail="Similar video search failed")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        workers=1  # Use single worker for model loading
    )

