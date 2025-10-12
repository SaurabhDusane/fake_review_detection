# Fake News Detection System - Deployment Guide

## 🚀 Quick Start

### Prerequisites
- Docker and Docker Compose installed
- 8GB+ RAM available
- 50GB+ disk space
- Internet connection for model downloads

### 1. Clone and Setup
```bash
git clone <repository-url>
cd fake_review_detec
python scripts/setup.py
```

### 2. Start Services
```bash
docker-compose up -d
```

### 3. Verify Installation
```bash
python scripts/test_system.py
```

### 4. Access Services
- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **Monitoring**: http://localhost:8501
- **Grafana**: http://localhost:3000 (admin/admin)

## 📋 Service Overview

| Service | Port | Description |
|---------|------|-------------|
| API | 8000 | Main FastAPI application |
| Redis | 6379 | Caching and session storage |
| PostgreSQL | 5432 | Primary database |
| Prometheus | 9090 | Metrics collection |
| Grafana | 3000 | Monitoring dashboards |
| Monitoring | 8501 | Streamlit dashboard |

## 🔧 Configuration

### Environment Variables
Create `.env` file with:
```bash
DATABASE_URL=postgresql://postgres:password@postgres:5432/fake_news_db
REDIS_URL=redis://redis:6379
MODEL_CACHE_DIR=/app/models
JWT_SECRET=your-secret-key
```

### Model Configuration
Edit `config/model_config.yaml`:
```yaml
model:
  name: "bert-base-uncased"
  max_length: 512
  batch_size: 16
  learning_rate: 5e-5
```

## 📊 Monitoring

### Key Metrics
- **System Health**: CPU, Memory, GPU usage
- **Model Performance**: Accuracy, Precision, Recall, F1
- **API Performance**: Response time, Throughput, Error rate
- **Business KPIs**: Videos processed, Detection rate

### Alerting
Configure alerts in `config/monitoring_config.yaml`:
```yaml
alert_thresholds:
  cpu_usage: 80.0
  memory_usage: 85.0
  model_accuracy: 0.7
  error_rate: 0.1
```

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
python scripts/test_system.py --url http://localhost:8000
```

## 🚀 Production Deployment

### AWS ECS
```bash
cd terraform
terraform init
terraform plan
terraform apply
```

### Kubernetes
```bash
kubectl apply -f k8s/
```

### Docker Swarm
```bash
docker stack deploy -c docker-compose.prod.yml fake-news-detection
```

## 🔍 Troubleshooting

### Common Issues

1. **Service won't start**
   - Check Docker daemon is running
   - Verify ports are not in use
   - Check logs: `docker-compose logs`

2. **Model loading fails**
   - Ensure sufficient disk space
   - Check internet connection
   - Verify model paths in config

3. **High memory usage**
   - Reduce batch size in config
   - Enable model quantization
   - Scale horizontally

4. **Slow inference**
   - Enable GPU acceleration
   - Optimize model architecture
   - Use model caching

### Logs
```bash
# API logs
docker-compose logs api

# All services
docker-compose logs

# Follow logs
docker-compose logs -f
```

### Performance Tuning
- **GPU**: Enable CUDA for faster inference
- **Memory**: Increase Docker memory limits
- **CPU**: Use multi-core processing
- **Storage**: Use SSD for better I/O

## 📈 Scaling

### Horizontal Scaling
```bash
docker-compose up -d --scale api=3
```

### Vertical Scaling
- Increase container memory limits
- Use larger instance types
- Enable GPU acceleration

### Load Balancing
- Use nginx or HAProxy
- Configure health checks
- Implement circuit breakers

## 🔒 Security

### Production Security
- Enable HTTPS/TLS
- Use strong JWT secrets
- Implement rate limiting
- Enable authentication
- Use secrets management

### Network Security
- Configure firewall rules
- Use VPC for AWS deployment
- Enable DDoS protection
- Monitor network traffic

## 📚 Additional Resources

- [API Documentation](http://localhost:8000/docs)
- [Monitoring Dashboard](http://localhost:8501)
- [Grafana Dashboards](http://localhost:3000)
- [System Logs](./logs/)

## 🆘 Support

- **Issues**: Create GitHub issue
- **Documentation**: Check README.md
- **Community**: Join Discord/Slack
- **Email**: support@fakenewsdetection.com

