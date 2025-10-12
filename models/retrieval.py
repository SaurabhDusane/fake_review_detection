"""
Retrieval and Embedding System for Video Content Analysis
Implements semantic search and similarity matching for fake news detection
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional, Union
import faiss
import pickle
import json
import logging
from dataclasses import dataclass
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import cv2
from PIL import Image
import hashlib
import os
from datetime import datetime
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)

@dataclass
class VideoEmbedding:
    """Video embedding data structure"""
    video_id: str
    visual_embedding: np.ndarray
    textual_embedding: np.ndarray
    audio_embedding: Optional[np.ndarray] = None
    metadata: Dict = None
    timestamp: str = None

@dataclass
class SearchResult:
    """Search result from retrieval system"""
    video_id: str
    similarity_score: float
    metadata: Dict
    embedding_type: str

class VisualEmbedder:
    """Visual embedding generator using CLIP and custom CNN"""
    
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        self.model_name = model_name
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load CLIP model
        from transformers import CLIPProcessor, CLIPModel
        self.clip_model = CLIPModel.from_pretrained(model_name)
        self.clip_processor = CLIPProcessor.from_pretrained(model_name)
        
        # Custom CNN for additional visual features
        self.cnn_encoder = self._build_cnn_encoder()
        
        self.clip_model.to(self.device)
        self.cnn_encoder.to(self.device)
        
    def _build_cnn_encoder(self) -> nn.Module:
        """Build custom CNN encoder for visual features"""
        return nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 512)
        )
    
    def extract_visual_features(self, frames: List[np.ndarray]) -> np.ndarray:
        """Extract visual features from video frames"""
        if not frames:
            return np.zeros(512)
        
        # Process frames with CLIP
        clip_features = []
        for frame in frames[:10]:  # Sample up to 10 frames
            pil_image = Image.fromarray(frame)
            inputs = self.clip_processor(images=pil_image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                image_features = self.clip_model.get_image_features(**inputs)
                clip_features.append(image_features.cpu().numpy())
        
        # Process frames with custom CNN
        cnn_features = []
        for frame in frames[:10]:
            pil_image = Image.fromarray(frame)
            tensor_frame = torch.tensor(np.array(pil_image)).permute(2, 0, 1).float() / 255.0
            tensor_frame = tensor_frame.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                cnn_feat = self.cnn_encoder(tensor_frame)
                cnn_features.append(cnn_feat.cpu().numpy())
        
        # Combine features
        clip_combined = np.mean(clip_features, axis=0).flatten()
        cnn_combined = np.mean(cnn_features, axis=0).flatten()
        
        # Normalize and combine
        combined_features = np.concatenate([clip_combined, cnn_combined])
        return combined_features / np.linalg.norm(combined_features)

class TextualEmbedder:
    """Textual embedding generator using multiple models"""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Multiple embedding models for robustness
        self.sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')
        self.sentence_transformer_large = SentenceTransformer('all-mpnet-base-v2')
        
        # BERT-based model for contextual embeddings
        self.bert_tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
        self.bert_model = AutoModel.from_pretrained('bert-base-uncased')
        self.bert_model.to(self.device)
    
    def extract_textual_features(self, texts: List[str]) -> np.ndarray:
        """Extract textual features from text content"""
        if not texts:
            return np.zeros(768)
        
        # Combine all text
        combined_text = " ".join(texts)
        
        # Sentence transformer embeddings
        st_embedding = self.sentence_transformer.encode(combined_text)
        st_large_embedding = self.sentence_transformer_large.encode(combined_text)
        
        # BERT contextual embedding
        bert_inputs = self.bert_tokenizer(combined_text, return_tensors="pt", 
                                        truncation=True, max_length=512).to(self.device)
        
        with torch.no_grad():
            bert_outputs = self.bert_model(**bert_inputs)
            bert_embedding = bert_outputs.last_hidden_state.mean(dim=1).cpu().numpy().flatten()
        
        # Combine embeddings
        combined_embedding = np.concatenate([st_embedding, st_large_embedding, bert_embedding])
        return combined_embedding / np.linalg.norm(combined_embedding)

class AudioEmbedder:
    """Audio embedding generator (placeholder for future implementation)"""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # Placeholder for audio processing models
        pass
    
    def extract_audio_features(self, audio_path: str) -> np.ndarray:
        """Extract audio features from video"""
        # Placeholder implementation
        # In a real implementation, you would use models like Wav2Vec2 or Whisper
        return np.random.randn(128)  # Placeholder features

class EmbeddingDatabase:
    """Database for storing and managing video embeddings"""
    
    def __init__(self, db_path: str = "data/embeddings.db"):
        self.db_path = db_path
        self._init_database()
    
    def _init_database(self):
        """Initialize SQLite database"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS video_embeddings (
                video_id TEXT PRIMARY KEY,
                visual_embedding BLOB,
                textual_embedding BLOB,
                audio_embedding BLOB,
                metadata TEXT,
                timestamp TEXT,
                file_hash TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS similarity_cache (
                video_id_1 TEXT,
                video_id_2 TEXT,
                similarity_score REAL,
                embedding_type TEXT,
                timestamp TEXT,
                PRIMARY KEY (video_id_1, video_id_2, embedding_type)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def store_embedding(self, embedding: VideoEmbedding):
        """Store video embedding in database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Serialize embeddings
        visual_blob = pickle.dumps(embedding.visual_embedding)
        textual_blob = pickle.dumps(embedding.textual_embedding)
        audio_blob = pickle.dumps(embedding.audio_embedding) if embedding.audio_embedding is not None else None
        
        cursor.execute('''
            INSERT OR REPLACE INTO video_embeddings 
            (video_id, visual_embedding, textual_embedding, audio_embedding, metadata, timestamp, file_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            embedding.video_id,
            visual_blob,
            textual_blob,
            audio_blob,
            json.dumps(embedding.metadata) if embedding.metadata else None,
            embedding.timestamp or datetime.now().isoformat(),
            self._compute_file_hash(embedding.video_id)
        ))
        
        conn.commit()
        conn.close()
    
    def get_embedding(self, video_id: str) -> Optional[VideoEmbedding]:
        """Retrieve video embedding from database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT visual_embedding, textual_embedding, audio_embedding, metadata, timestamp
            FROM video_embeddings WHERE video_id = ?
        ''', (video_id,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return VideoEmbedding(
                video_id=video_id,
                visual_embedding=pickle.loads(row[0]),
                textual_embedding=pickle.loads(row[1]),
                audio_embedding=pickle.loads(row[2]) if row[2] else None,
                metadata=json.loads(row[3]) if row[3] else None,
                timestamp=row[4]
            )
        return None
    
    def _compute_file_hash(self, video_id: str) -> str:
        """Compute hash for file integrity checking"""
        # Placeholder implementation
        return hashlib.md5(video_id.encode()).hexdigest()

class FAISSIndex:
    """FAISS-based similarity search index"""
    
    def __init__(self, embedding_dim: int, index_type: str = "IVF"):
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.index = None
        self.video_ids = []
        self._init_index()
    
    def _init_index(self):
        """Initialize FAISS index"""
        if self.index_type == "IVF":
            # Inverted File index for large datasets
            quantizer = faiss.IndexFlatL2(self.embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, 100)
        else:
            # Flat index for smaller datasets
            self.index = faiss.IndexFlatL2(self.embedding_dim)
    
    def add_embeddings(self, embeddings: np.ndarray, video_ids: List[str]):
        """Add embeddings to the index"""
        if self.index_type == "IVF" and not self.index.is_trained:
            self.index.train(embeddings)
        
        self.index.add(embeddings)
        self.video_ids.extend(video_ids)
    
    def search(self, query_embedding: np.ndarray, k: int = 10) -> List[SearchResult]:
        """Search for similar embeddings"""
        query_embedding = query_embedding.reshape(1, -1)
        distances, indices = self.index.search(query_embedding, k)
        
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.video_ids):
                similarity_score = 1.0 / (1.0 + distance)  # Convert distance to similarity
                results.append(SearchResult(
                    video_id=self.video_ids[idx],
                    similarity_score=similarity_score,
                    metadata={},
                    embedding_type="combined"
                ))
        
        return results

class VideoRetrievalSystem:
    """Main video retrieval system"""
    
    def __init__(self, 
                 db_path: str = "data/embeddings.db",
                 index_path: str = "data/faiss_index"):
        self.db_path = db_path
        self.index_path = index_path
        
        # Initialize components
        self.visual_embedder = VisualEmbedder()
        self.textual_embedder = TextualEmbedder()
        self.audio_embedder = AudioEmbedder()
        self.embedding_db = EmbeddingDatabase(db_path)
        
        # Initialize FAISS indices
        self.visual_index = FAISSIndex(1024, "IVF")  # CLIP + CNN features
        self.textual_index = FAISSIndex(2304, "IVF")  # Multiple text embeddings
        self.combined_index = FAISSIndex(3328, "IVF")  # Combined features
        
        self._load_indices()
    
    def process_video(self, video_path: str, metadata: Dict = None) -> VideoEmbedding:
        """Process video and generate embeddings"""
        video_id = os.path.basename(video_path)
        
        # Extract frames
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0
        max_frames = 30
        
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            frame_count += 1
        
        cap.release()
        
        # Generate embeddings
        visual_embedding = self.visual_embedder.extract_visual_features(frames)
        textual_embedding = self.textual_embedder.extract_textual_features([])  # Placeholder
        audio_embedding = self.audio_embedder.extract_audio_features(video_path)
        
        # Create embedding object
        embedding = VideoEmbedding(
            video_id=video_id,
            visual_embedding=visual_embedding,
            textual_embedding=textual_embedding,
            audio_embedding=audio_embedding,
            metadata=metadata or {},
            timestamp=datetime.now().isoformat()
        )
        
        # Store in database
        self.embedding_db.store_embedding(embedding)
        
        return embedding
    
    def build_indices(self):
        """Build FAISS indices from database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT video_id, visual_embedding, textual_embedding FROM video_embeddings')
        rows = cursor.fetchall()
        conn.close()
        
        if not rows:
            logger.warning("No embeddings found in database")
            return
        
        video_ids = []
        visual_embeddings = []
        textual_embeddings = []
        combined_embeddings = []
        
        for row in rows:
            video_id, visual_blob, textual_blob = row
            visual_emb = pickle.loads(visual_blob)
            textual_emb = pickle.loads(textual_blob)
            
            video_ids.append(video_id)
            visual_embeddings.append(visual_emb)
            textual_embeddings.append(textual_emb)
            combined_embeddings.append(np.concatenate([visual_emb, textual_emb]))
        
        # Build indices
        self.visual_index.add_embeddings(np.array(visual_embeddings), video_ids)
        self.textual_index.add_embeddings(np.array(textual_embeddings), video_ids)
        self.combined_index.add_embeddings(np.array(combined_embeddings), video_ids)
        
        # Save indices
        self._save_indices()
        
        logger.info(f"Built indices for {len(video_ids)} videos")
    
    def search_similar_videos(self, 
                            query_video_path: str, 
                            k: int = 10,
                            embedding_type: str = "combined") -> List[SearchResult]:
        """Search for similar videos"""
        # Process query video
        query_embedding = self.process_video(query_video_path)
        
        # Select appropriate index
        if embedding_type == "visual":
            query_vector = query_embedding.visual_embedding
            index = self.visual_index
        elif embedding_type == "textual":
            query_vector = query_embedding.textual_embedding
            index = self.textual_index
        else:  # combined
            query_vector = np.concatenate([
                query_embedding.visual_embedding,
                query_embedding.textual_embedding
            ])
            index = self.combined_index
        
        # Search
        results = index.search(query_vector, k)
        
        # Add metadata from database
        for result in results:
            embedding = self.embedding_db.get_embedding(result.video_id)
            if embedding:
                result.metadata = embedding.metadata
        
        return results
    
    def _save_indices(self):
        """Save FAISS indices to disk"""
        os.makedirs(self.index_path, exist_ok=True)
        
        faiss.write_index(self.visual_index.index, f"{self.index_path}/visual.index")
        faiss.write_index(self.textual_index.index, f"{self.index_path}/textual.index")
        faiss.write_index(self.combined_index.index, f"{self.index_path}/combined.index")
        
        # Save video IDs
        with open(f"{self.index_path}/video_ids.pkl", 'wb') as f:
            pickle.dump({
                'visual': self.visual_index.video_ids,
                'textual': self.textual_index.video_ids,
                'combined': self.combined_index.video_ids
            }, f)
    
    def _load_indices(self):
        """Load FAISS indices from disk"""
        if not os.path.exists(self.index_path):
            return
        
        try:
            # Load indices
            self.visual_index.index = faiss.read_index(f"{self.index_path}/visual.index")
            self.textual_index.index = faiss.read_index(f"{self.index_path}/textual.index")
            self.combined_index.index = faiss.read_index(f"{self.index_path}/combined.index")
            
            # Load video IDs
            with open(f"{self.index_path}/video_ids.pkl", 'rb') as f:
                video_ids = pickle.load(f)
                self.visual_index.video_ids = video_ids['visual']
                self.textual_index.video_ids = video_ids['textual']
                self.combined_index.video_ids = video_ids['combined']
            
            logger.info("Loaded FAISS indices from disk")
        except Exception as e:
            logger.warning(f"Could not load indices: {e}")

# Utility functions
def create_sample_retrieval_data():
    """Create sample data for testing retrieval system"""
    sample_videos = [
        {
            'path': 'data/sample_video1.mp4',
            'metadata': {
                'title': 'Breaking News: Major Event',
                'source': 'reliable_news',
                'category': 'news',
                'upload_date': '2024-01-15'
            }
        },
        {
            'path': 'data/sample_video2.mp4',
            'metadata': {
                'title': 'Shocking Truth Revealed',
                'source': 'questionable_source',
                'category': 'conspiracy',
                'upload_date': '2024-01-20'
            }
        }
    ]
    return sample_videos

if __name__ == "__main__":
    # Initialize retrieval system
    retrieval_system = VideoRetrievalSystem()
    
    # Test with sample data
    sample_data = create_sample_retrieval_data()
    
    # Process sample videos
    for video_data in sample_data:
        try:
            embedding = retrieval_system.process_video(
                video_data['path'],
                video_data['metadata']
            )
            print(f"Processed video: {embedding.video_id}")
            print(f"Visual embedding shape: {embedding.visual_embedding.shape}")
            print(f"Textual embedding shape: {embedding.textual_embedding.shape}")
            print("-" * 50)
        except Exception as e:
            print(f"Error processing {video_data['path']}: {str(e)}")
    
    # Build indices
    retrieval_system.build_indices()
    
    # Test search
    if sample_data:
        query_video = sample_data[0]['path']
        results = retrieval_system.search_similar_videos(query_video, k=5)
        
        print(f"\nSimilar videos to {os.path.basename(query_video)}:")
        for result in results:
            print(f"- {result.video_id}: {result.similarity_score:.3f}")

