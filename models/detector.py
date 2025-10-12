"""
Multi-modal Fake News Video Detection System
Core detection pipeline with PyTorch and OpenCV
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from PIL import Image
import json
import logging
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from transformers import (
    AutoTokenizer, AutoModel, 
    CLIPProcessor, CLIPModel,
    BlipProcessor, BlipForConditionalGeneration
)
import torchvision.transforms as transforms
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DetectionResult:
    """Result of fake news detection"""
    video_id: str
    is_fake: bool
    confidence: float
    reasoning: str
    features: Dict[str, float]
    timestamp: str
    model_version: str

class VideoProcessor:
    """Processes video files for multi-modal analysis"""
    
    def __init__(self, max_frames: int = 30, frame_size: Tuple[int, int] = (224, 224)):
        self.max_frames = max_frames
        self.frame_size = frame_size
        self.transform = transforms.Compose([
            transforms.Resize(frame_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def extract_frames(self, video_path: str) -> List[np.ndarray]:
        """Extract frames from video file"""
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_indices = np.linspace(0, total_frames - 1, self.max_frames, dtype=int)
        
        for i, frame_idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
        
        cap.release()
        return frames
    
    def preprocess_frames(self, frames: List[np.ndarray]) -> torch.Tensor:
        """Preprocess frames for model input"""
        processed_frames = []
        for frame in frames:
            pil_image = Image.fromarray(frame)
            tensor_frame = self.transform(pil_image)
            processed_frames.append(tensor_frame)
        
        return torch.stack(processed_frames)

class MultiModalEncoder(nn.Module):
    """Multi-modal encoder combining visual and textual features"""
    
    def __init__(self, 
                 visual_dim: int = 512,
                 text_dim: int = 768,
                 hidden_dim: int = 1024,
                 num_classes: int = 2):
        super().__init__()
        
        # Visual encoder (using CLIP visual encoder)
        self.visual_encoder = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.visual_projection = nn.Linear(self.visual_encoder.config.vision_config.hidden_size, visual_dim)
        
        # Text encoder
        self.text_encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.text_projection = nn.Linear(384, text_dim)  # all-MiniLM-L6-v2 output dim
        
        # Fusion layers
        self.fusion_layer = nn.Sequential(
            nn.Linear(visual_dim + text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Classification head
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)
        
    def forward(self, images: torch.Tensor, texts: List[str]) -> torch.Tensor:
        """Forward pass through multi-modal encoder"""
        batch_size = images.size(0)
        
        # Visual features
        visual_features = self.visual_encoder.get_image_features(images)
        visual_features = self.visual_projection(visual_features)
        
        # Text features
        text_features = self.text_encoder.encode(texts, convert_to_tensor=True)
        text_features = self.text_projection(text_features)
        
        # Concatenate features
        combined_features = torch.cat([visual_features, text_features], dim=1)
        
        # Fusion and classification
        fused_features = self.fusion_layer(combined_features)
        logits = self.classifier(fused_features)
        
        return logits

class TemporalAttention(nn.Module):
    """Temporal attention mechanism for video sequence analysis"""
    
    def __init__(self, feature_dim: int, num_heads: int = 8):
        super().__init__()
        self.attention = nn.MultiheadAttention(feature_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(feature_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply temporal attention"""
        attended, _ = self.attention(x, x, x)
        return self.norm(attended + x)

class VideoFakeNewsDetector(nn.Module):
    """Main fake news detection model"""
    
    def __init__(self, 
                 visual_dim: int = 512,
                 text_dim: int = 768,
                 hidden_dim: int = 1024,
                 num_classes: int = 2,
                 max_frames: int = 30):
        super().__init__()
        
        self.max_frames = max_frames
        
        # Multi-modal encoder
        self.multimodal_encoder = MultiModalEncoder(visual_dim, text_dim, hidden_dim, num_classes)
        
        # Temporal processing
        self.temporal_attention = TemporalAttention(visual_dim + text_dim)
        
        # Frame-level processing
        self.frame_processor = nn.Sequential(
            nn.Linear(visual_dim + text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Final classification
        self.final_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
    def forward(self, video_frames: torch.Tensor, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Forward pass for video fake news detection"""
        batch_size, num_frames = video_frames.size(0), video_frames.size(1)
        
        # Process each frame
        frame_features = []
        for i in range(num_frames):
            frame_batch = video_frames[:, i]  # [batch_size, channels, height, width]
            frame_logits = self.multimodal_encoder(frame_batch, texts)
            frame_features.append(frame_logits)
        
        # Stack frame features
        frame_features = torch.stack(frame_features, dim=1)  # [batch_size, num_frames, num_classes]
        
        # Apply temporal attention
        attended_features = self.temporal_attention(frame_features)
        
        # Aggregate temporal features
        temporal_features = torch.mean(attended_features, dim=1)  # [batch_size, num_classes]
        
        # Final classification
        final_logits = self.final_classifier(temporal_features)
        
        return {
            'logits': final_logits,
            'frame_logits': frame_features,
            'temporal_features': temporal_features
        }

class FakeNewsDetector:
    """Main fake news detection pipeline"""
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.video_processor = VideoProcessor()
        
        # Initialize models
        self.model = VideoFakeNewsDetector()
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-caption-base")
        self.blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-caption-base")
        
        # Move models to device
        self.model.to(device)
        self.blip_model.to(device)
        
        # Load pre-trained weights if available
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        
        logger.info(f"FakeNewsDetector initialized on device: {device}")
    
    def extract_text_from_video(self, video_path: str) -> List[str]:
        """Extract text content from video using OCR and speech recognition"""
        frames = self.video_processor.extract_frames(video_path)
        texts = []
        
        # Extract text from frames using BLIP
        for frame in frames[:5]:  # Sample first 5 frames
            pil_image = Image.fromarray(frame)
            inputs = self.blip_processor(pil_image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                out = self.blip_model.generate(**inputs, max_length=50)
                caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
                texts.append(caption)
        
        return texts
    
    def detect_fake_news(self, video_path: str, metadata: Dict = None) -> DetectionResult:
        """Main detection function"""
        try:
            # Extract frames
            frames = self.video_processor.extract_frames(video_path)
            if not frames:
                raise ValueError("No frames extracted from video")
            
            # Extract text content
            texts = self.extract_text_from_video(video_path)
            
            # Preprocess frames
            processed_frames = self.video_processor.preprocess_frames(frames)
            processed_frames = processed_frames.unsqueeze(0).to(self.device)  # Add batch dimension
            
            # Run detection
            with torch.no_grad():
                outputs = self.model(processed_frames, texts)
                logits = outputs['logits']
                probabilities = F.softmax(logits, dim=1)
                confidence = torch.max(probabilities).item()
                prediction = torch.argmax(logits, dim=1).item()
            
            # Generate reasoning
            reasoning = self._generate_reasoning(outputs, texts, metadata)
            
            # Extract features for analysis
            features = self._extract_features(outputs, texts)
            
            return DetectionResult(
                video_id=os.path.basename(video_path),
                is_fake=bool(prediction),
                confidence=confidence,
                reasoning=reasoning,
                features=features,
                timestamp=str(datetime.now()),
                model_version="1.0.0"
            )
            
        except Exception as e:
            logger.error(f"Error in fake news detection: {str(e)}")
            raise
    
    def _generate_reasoning(self, outputs: Dict, texts: List[str], metadata: Dict = None) -> str:
        """Generate human-readable reasoning for the detection"""
        frame_logits = outputs['frame_logits']
        temporal_features = outputs['temporal_features']
        
        # Analyze frame-level predictions
        frame_predictions = torch.argmax(frame_logits, dim=2)
        fake_frame_ratio = torch.mean((frame_predictions == 1).float()).item()
        
        reasoning_parts = []
        
        if fake_frame_ratio > 0.7:
            reasoning_parts.append("High proportion of frames show suspicious patterns")
        elif fake_frame_ratio > 0.4:
            reasoning_parts.append("Moderate suspicious patterns detected across frames")
        else:
            reasoning_parts.append("Low suspicious patterns detected")
        
        # Analyze text content
        if texts:
            avg_text_length = np.mean([len(text.split()) for text in texts])
            if avg_text_length < 5:
                reasoning_parts.append("Limited textual content detected")
            elif avg_text_length > 20:
                reasoning_parts.append("Rich textual content analyzed")
        
        # Add metadata analysis if available
        if metadata:
            if metadata.get('source_reliability', 0) < 0.5:
                reasoning_parts.append("Source reliability concerns")
            if metadata.get('view_count', 0) > 1000000:
                reasoning_parts.append("High viral potential detected")
        
        return ". ".join(reasoning_parts) + "."
    
    def _extract_features(self, outputs: Dict, texts: List[str]) -> Dict[str, float]:
        """Extract interpretable features for analysis"""
        frame_logits = outputs['frame_logits']
        temporal_features = outputs['temporal_features']
        
        features = {
            'fake_frame_ratio': torch.mean((torch.argmax(frame_logits, dim=2) == 1).float()).item(),
            'confidence_variance': torch.var(torch.softmax(frame_logits, dim=2)[:, :, 1]).item(),
            'temporal_consistency': torch.std(temporal_features).item(),
            'text_length': np.mean([len(text.split()) for text in texts]) if texts else 0,
            'num_frames_analyzed': frame_logits.size(1)
        }
        
        return features
    
    def save_model(self, path: str):
        """Save the trained model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': self.model.__dict__,
            'timestamp': datetime.now().isoformat()
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load a trained model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Model loaded from {path}")

# Utility functions
def create_sample_data():
    """Create sample data for testing"""
    sample_videos = [
        {
            'path': 'data/sample_video1.mp4',
            'metadata': {
                'source_reliability': 0.8,
                'view_count': 50000,
                'upload_date': '2024-01-15'
            }
        },
        {
            'path': 'data/sample_video2.mp4',
            'metadata': {
                'source_reliability': 0.3,
                'view_count': 2000000,
                'upload_date': '2024-01-20'
            }
        }
    ]
    return sample_videos

if __name__ == "__main__":
    # Initialize detector
    detector = FakeNewsDetector()
    
    # Test with sample data
    sample_data = create_sample_data()
    
    for video_data in sample_data:
        try:
            result = detector.detect_fake_news(
                video_data['path'], 
                video_data['metadata']
            )
            print(f"Video: {result.video_id}")
            print(f"Fake: {result.is_fake}")
            print(f"Confidence: {result.confidence:.3f}")
            print(f"Reasoning: {result.reasoning}")
            print("-" * 50)
        except Exception as e:
            print(f"Error processing {video_data['path']}: {str(e)}")

