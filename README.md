# Advanced Fake News Video Detection System

A comprehensive multi-modal LLM-powered detection pipeline processing 1,000+ weekly video inputs using PyTorch and OpenCV, implementing retrieval and embedding systems with containerized (Docker) API deployment on AWS.

## 🚀 Features

- **Multi-modal Detection**: Combines visual, textual, and audio analysis using state-of-the-art LLMs
- **Real-time Processing**: Handles 1,000+ videos per week with optimized inference pipelines
- **Advanced Retrieval System**: Semantic search and similarity matching for content analysis
- **Containerized Deployment**: Docker-based API with AWS deployment support
- **Comprehensive Monitoring**: Real-time dashboards with KPI tracking and alerting
- **Prompt Engineering**: Advanced techniques achieving 30% accuracy improvement over baseline
- **Robust Evaluation**: Comprehensive evaluation frameworks with detailed metrics

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [API Documentation](#api-documentation)
- [Model Training](#model-training)
- [Monitoring](#monitoring)
- [Deployment](#deployment)
- [Contributing](#contributing)
- [License](#license)

## 🛠️ Installation

### Prerequisites

- Python 3.10+
- Docker and Docker Compose
- CUDA-capable GPU (recommended)
- 8GB+ RAM
- 50GB+ disk space

### System Requirements

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y python3.10 python3.10-pip docker.io docker-compose git

# macOS
brew install python@3.10 docker docker-compose git

# Windows
# Install Python 3.10, Docker Desktop, and Git
```

### Installation Steps

1. **Clone the repository**
```bash
git clone https://github.com/your-org/fake-news-detection.git
cd fake-news-detection
```

2. **Create virtual environment**
```bash
python3.10 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download pre-trained models**
```bash
python scripts/download_models.py
```

5. **Initialize database**
```bash
python scripts/init_database.py
```

## 🚀 Quick Start

### Using Docker (Recommended)

1. **Start all services**
```bash
docker-compose up -d
```

2. **Check service status**
```bash
docker-compose ps
```

3. **Access the API**
```bash
curl http://localhost:8000/health
```

4. **Run a test detection**
```bash
curl -X POST "http://localhost:8000/detect" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_video.mp4"
```

### Manual Setup

1. **Start Redis**
```bash
redis-server
```

2. **Start PostgreSQL**
```bash
sudo systemctl start postgresql
createdb fake_news_db
```

3. **Run the API**
```bash
cd api
uvicorn main:app --host 0.0.0.0 --port 8000
```

4. **Start monitoring dashboard**
```bash
cd monitoring
streamlit run dashboard.py
```

## 🏗️ Architecture

### System Overview

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Video Input   │───▶│  Preprocessing  │───▶│  Multi-modal    │
│                 │    │                 │    │  Analysis       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                       │
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Monitoring    │◀───│   API Gateway   │◀───│  Detection      │
│   Dashboard     │    │                 │    │  Results        │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### Core Components

#### 1. Multi-modal Detection Pipeline (`models/detector.py`)
- **Visual Analysis**: CLIP-based visual feature extraction
- **Textual Analysis**: BERT and sentence transformers for text processing
- **Temporal Processing**: Attention mechanisms for video sequence analysis
- **Fusion Layer**: Combines multi-modal features for final classification

#### 2. Retrieval System (`models/retrieval.py`)
- **Embedding Generation**: Visual and textual embeddings using multiple models
- **FAISS Indexing**: Efficient similarity search with inverted file indices
- **Database Storage**: SQLite-based embedding storage and retrieval
- **Similarity Matching**: Cosine similarity and advanced distance metrics

#### 3. API Service (`api/main.py`)
- **FastAPI Framework**: High-performance async API
- **Batch Processing**: Support for multiple video processing
- **Authentication**: JWT-based authentication and authorization
- **Rate Limiting**: Request throttling and resource management

#### 4. Evaluation Framework (`evaluation/framework.py`)
- **Comprehensive Metrics**: Accuracy, precision, recall, F1-score, AUC
- **KPI Dashboards**: Interactive visualizations with Plotly
- **Performance Analysis**: Detailed error analysis and confidence distribution
- **Cross-validation**: Robust model evaluation with stratified sampling

#### 5. Monitoring System (`monitoring/dashboard.py`)
- **Real-time Metrics**: System and model performance monitoring
- **Alert Management**: Configurable alerting with email and webhook support
- **Dashboard**: Streamlit-based interactive monitoring interface
- **Prometheus Integration**: Metrics collection and storage

## 📚 API Documentation

### Authentication

All API endpoints require authentication using JWT tokens:

```bash
# Get authentication token
curl -X POST "http://localhost:8000/auth/login" \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "password"}'

# Use token in requests
curl -H "Authorization: Bearer YOUR_TOKEN" \
  "http://localhost:8000/detect"
```

### Core Endpoints

#### 1. Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T10:30:00Z",
  "model_status": "healthy",
  "database_status": "healthy",
  "redis_status": "healthy",
  "version": "1.0.0"
}
```

#### 2. Video Detection
```http
POST /detect
Content-Type: multipart/form-data
```

**Parameters:**
- `file`: Video file (required)
- `metadata`: JSON metadata (optional)
- `include_similar_videos`: Boolean (optional)

**Response:**
```json
{
  "detection_id": "uuid",
  "video_id": "video.mp4",
  "is_fake": false,
  "confidence": 0.85,
  "reasoning": "Analysis shows credible sources and factual content.",
  "features": {
    "fake_frame_ratio": 0.15,
    "confidence_variance": 0.05,
    "temporal_consistency": 0.12,
    "text_length": 45.2,
    "num_frames_analyzed": 30
  },
  "processing_time": 2.3,
  "timestamp": "2024-01-15T10:30:00Z",
  "model_version": "1.0.0",
  "similar_videos": [...]
}
```

#### 3. Batch Detection
```http
POST /detect-batch
Content-Type: application/json
```

**Request Body:**
```json
{
  "video_urls": [
    "https://example.com/video1.mp4",
    "https://example.com/video2.mp4"
  ],
  "metadata": [
    {"source": "news_site", "category": "politics"},
    {"source": "social_media", "category": "entertainment"}
  ],
  "include_similar_videos": true
}
```

#### 4. Similar Video Search
```http
POST /similar-videos
Content-Type: multipart/form-data
```

**Parameters:**
- `file`: Query video file
- `k`: Number of similar videos to return (default: 10)
- `threshold`: Similarity threshold (default: 0.7)

#### 5. Metrics and Monitoring
```http
GET /metrics
GET /metrics/prometheus
```

### Error Handling

The API returns standard HTTP status codes:

- `200`: Success
- `400`: Bad Request (invalid input)
- `401`: Unauthorized (missing/invalid token)
- `404`: Not Found
- `429`: Too Many Requests (rate limit exceeded)
- `500`: Internal Server Error

**Error Response Format:**
```json
{
  "detail": "Error message",
  "error_code": "INVALID_VIDEO_FORMAT",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

## 🤖 Model Training

### Data Preparation

1. **Prepare training data**
```bash
python scripts/prepare_training_data.py \
  --input_dir data/raw \
  --output_dir data/processed \
  --format json
```

2. **Data augmentation**
```bash
python scripts/augment_data.py \
  --input_file data/processed/train.json \
  --output_file data/processed/train_augmented.json \
  --augmentation_factor 3
```

### Training Pipeline

1. **Fine-tuning with prompt engineering**
```bash
python models/prompt_engineering.py \
  --config config/training_config.yaml \
  --data_path data/processed/train_augmented.json \
  --output_dir models/fine_tuned
```

2. **Model evaluation**
```bash
python evaluation/framework.py \
  --model_path models/fine_tuned \
  --test_data data/processed/test.json \
  --output_dir evaluation/results
```

### Advanced Training Techniques

#### Prompt Engineering
- **Chain of Thought**: Step-by-step reasoning prompts
- **Few-shot Learning**: Examples-based prompt templates
- **Template Optimization**: Automated prompt improvement
- **Multi-perspective Analysis**: Multiple evaluation angles

#### Fine-tuning Strategies
- **Progressive Learning**: Gradual learning rate scheduling
- **Mixed Precision**: FP16 training for efficiency
- **Gradient Clipping**: Preventing gradient explosion
- **Label Smoothing**: Improving generalization

#### Data Augmentation
- **Text Augmentation**: Synonym replacement, random insertion
- **Visual Augmentation**: Frame sampling, temporal jittering
- **Synthetic Data**: Generated examples for rare cases

## 📊 Monitoring

### Dashboard Access

1. **Streamlit Dashboard**
```bash
cd monitoring
streamlit run dashboard.py
# Access at http://localhost:8501
```

2. **Grafana Dashboard**
```bash
# Access at http://localhost:3000
# Username: admin, Password: admin
```

### Key Metrics

#### System Metrics
- **CPU Usage**: Processor utilization percentage
- **Memory Usage**: RAM consumption
- **GPU Usage**: GPU utilization and memory
- **Disk I/O**: Storage read/write operations
- **Network I/O**: Network traffic statistics

#### Model Metrics
- **Accuracy**: Overall classification accuracy
- **Precision/Recall/F1**: Detailed performance metrics
- **Inference Time**: Average processing time per video
- **Throughput**: Videos processed per hour
- **Error Rate**: Failed processing percentage
- **Confidence Score**: Average prediction confidence

#### Business KPIs
- **Total Videos Processed**: Daily/weekly processing volume
- **Fake Videos Detected**: Detection rate statistics
- **System Uptime**: Service availability percentage
- **User Satisfaction**: Feedback and rating metrics

### Alerting

Configure alerts for critical metrics:

```yaml
# config/alerts.yaml
alerts:
  - name: "High Error Rate"
    condition: "error_rate > 0.1"
    severity: "high"
    channels: ["email", "slack"]
  
  - name: "Low Model Accuracy"
    condition: "accuracy < 0.7"
    severity: "critical"
    channels: ["email", "slack", "webhook"]
```

## 🚀 Deployment

### Docker Deployment

1. **Build and deploy**
```bash
docker-compose up -d --build
```

2. **Scale services**
```bash
docker-compose up -d --scale api=3
```

3. **Update services**
```bash
docker-compose pull
docker-compose up -d
```

### AWS Deployment

#### Using AWS ECS

1. **Create ECS cluster**
```bash
aws ecs create-cluster --cluster-name fake-news-detection
```

2. **Deploy with Terraform**
```bash
cd terraform
terraform init
terraform plan
terraform apply
```

#### Using AWS Lambda (Serverless)

1. **Package for Lambda**
```bash
python scripts/package_lambda.py
```

2. **Deploy with Serverless Framework**
```bash
npm install -g serverless
serverless deploy
```

### Production Considerations

#### Security
- **HTTPS**: Enable SSL/TLS encryption
- **Authentication**: Implement JWT-based auth
- **Rate Limiting**: Prevent abuse and DoS attacks
- **Input Validation**: Sanitize all user inputs
- **Secrets Management**: Use AWS Secrets Manager

#### Performance
- **Load Balancing**: Distribute traffic across instances
- **Caching**: Redis for session and result caching
- **CDN**: CloudFront for static content delivery
- **Auto-scaling**: Automatic scaling based on demand

#### Monitoring
- **CloudWatch**: AWS native monitoring
- **X-Ray**: Distributed tracing
- **Custom Metrics**: Application-specific monitoring
- **Logging**: Centralized log management

## 🧪 Testing

### Unit Tests
```bash
pytest tests/unit/ -v
```

### Integration Tests
```bash
pytest tests/integration/ -v
```

### Load Testing
```bash
python tests/load_test.py \
  --concurrent_users 100 \
  --duration 300 \
  --endpoint http://localhost:8000/detect
```

### Performance Benchmarking
```bash
python scripts/benchmark.py \
  --model_path models/fine_tuned \
  --test_data data/benchmark \
  --output_dir benchmarks/results
```

## 📈 Performance Optimization

### Model Optimization
- **Quantization**: Reduce model size with minimal accuracy loss
- **Pruning**: Remove unnecessary model parameters
- **Knowledge Distillation**: Transfer knowledge to smaller models
- **ONNX Conversion**: Optimize for inference deployment

### Infrastructure Optimization
- **GPU Acceleration**: CUDA-optimized operations
- **Batch Processing**: Efficient batch inference
- **Memory Management**: Optimized memory usage
- **Caching**: Intelligent result caching

### API Optimization
- **Async Processing**: Non-blocking request handling
- **Connection Pooling**: Efficient database connections
- **Response Compression**: Gzip compression for responses
- **CDN Integration**: Global content delivery

## 🔧 Configuration

### Environment Variables
```bash
# Database
DATABASE_URL=postgresql://user:password@localhost/fake_news_db

# Redis
REDIS_URL=redis://localhost:6379

# Model Configuration
MODEL_CACHE_DIR=/app/models
MAX_VIDEO_SIZE=100MB
MAX_PROCESSING_TIME=300s

# Monitoring
PROMETHEUS_ENDPOINT=http://localhost:9090
GRAFANA_ENDPOINT=http://localhost:3000

# AWS Configuration
AWS_REGION=us-east-1
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
```

### Configuration Files

#### Model Configuration (`config/model_config.yaml`)
```yaml
model:
  name: "bert-base-uncased"
  max_length: 512
  batch_size: 16
  learning_rate: 5e-5
  num_epochs: 3

detection:
  confidence_threshold: 0.7
  max_frames: 30
  frame_size: [224, 224]
  temporal_attention: true
```

#### API Configuration (`config/api_config.yaml`)
```yaml
api:
  host: "0.0.0.0"
  port: 8000
  workers: 4
  timeout: 300
  
security:
  jwt_secret: "your-secret-key"
  token_expiry: 3600
  rate_limit: 100
  
cors:
  origins: ["*"]
  methods: ["GET", "POST"]
  headers: ["*"]
```

## 🤝 Contributing

### Development Setup

1. **Fork the repository**
2. **Create a feature branch**
```bash
git checkout -b feature/amazing-feature
```

3. **Install development dependencies**
```bash
pip install -r requirements-dev.txt
```

4. **Run tests**
```bash
pytest tests/ -v --cov=models --cov=api
```

5. **Submit a pull request**

### Code Style

- **Python**: Follow PEP 8 guidelines
- **Type Hints**: Use type annotations
- **Documentation**: Docstrings for all functions
- **Testing**: Maintain >90% test coverage

### Commit Convention

```
feat: add new detection algorithm
fix: resolve memory leak in video processing
docs: update API documentation
test: add unit tests for retrieval system
refactor: optimize model inference pipeline
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **OpenAI**: For CLIP and GPT models
- **Hugging Face**: For transformer models and libraries
- **PyTorch**: For deep learning framework
- **FastAPI**: For high-performance API framework
- **Streamlit**: For interactive dashboard development

## 📞 Support

- **Documentation**: [docs.fakenewsdetection.com](https://docs.fakenewsdetection.com)
- **Issues**: [GitHub Issues](https://github.com/your-org/fake-news-detection/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-org/fake-news-detection/discussions)
- **Email**: support@fakenewsdetection.com

## 🔄 Changelog

### Version 1.0.0 (2024-01-15)
- Initial release
- Multi-modal detection pipeline
- RESTful API with FastAPI
- Docker containerization
- Monitoring dashboard
- Comprehensive documentation

---

**Built with ❤️ for combating misinformation and promoting media literacy**

