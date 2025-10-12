#!/usr/bin/env python3
"""
Setup script for Fake News Detection System
Automates the installation and configuration process
"""

import os
import sys
import subprocess
import argparse
import logging
from pathlib import Path
import yaml
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SetupManager:
    """Manages system setup and configuration"""
    
    def __init__(self, config_path: str = "config/setup_config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()
        self.project_root = Path(__file__).parent
        
    def _load_config(self) -> dict:
        """Load setup configuration"""
        try:
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Config file {self.config_path} not found, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> dict:
        """Get default configuration"""
        return {
            'python_version': '3.10',
            'docker_compose': True,
            'download_models': True,
            'init_database': True,
            'create_directories': True,
            'install_dependencies': True,
            'setup_monitoring': True
        }
    
    def run_setup(self, options: dict = None):
        """Run complete setup process"""
        logger.info("Starting Fake News Detection System setup...")
        
        if options is None:
            options = self.config
        
        try:
            # Create project directories
            if options.get('create_directories', True):
                self._create_directories()
            
            # Install Python dependencies
            if options.get('install_dependencies', True):
                self._install_dependencies()
            
            # Download pre-trained models
            if options.get('download_models', True):
                self._download_models()
            
            # Initialize database
            if options.get('init_database', True):
                self._init_database()
            
            # Setup monitoring
            if options.get('setup_monitoring', True):
                self._setup_monitoring()
            
            # Create environment file
            self._create_env_file()
            
            # Validate installation
            self._validate_installation()
            
            logger.info("Setup completed successfully!")
            self._print_next_steps()
            
        except Exception as e:
            logger.error(f"Setup failed: {e}")
            sys.exit(1)
    
    def _create_directories(self):
        """Create necessary project directories"""
        logger.info("Creating project directories...")
        
        directories = [
            'data/raw',
            'data/processed',
            'data/embeddings',
            'models/pretrained',
            'models/fine_tuned',
            'logs',
            'evaluation/results',
            'evaluation/dashboards',
            'monitoring/grafana/dashboards',
            'monitoring/grafana/provisioning',
            'monitoring/rules',
            'tests/unit',
            'tests/integration',
            'scripts',
            'config'
        ]
        
        for directory in directories:
            dir_path = self.project_root / directory
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created directory: {directory}")
    
    def _install_dependencies(self):
        """Install Python dependencies"""
        logger.info("Installing Python dependencies...")
        
        try:
            # Check Python version
            python_version = sys.version_info
            if python_version.major != 3 or python_version.minor < 10:
                raise RuntimeError(f"Python 3.10+ required, found {python_version.major}.{python_version.minor}")
            
            # Install requirements
            subprocess.run([
                sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'
            ], check=True)
            
            logger.info("Dependencies installed successfully")
            
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to install dependencies: {e}")
    
    def _download_models(self):
        """Download pre-trained models"""
        logger.info("Downloading pre-trained models...")
        
        models_to_download = [
            'openai/clip-vit-base-patch32',
            'Salesforce/blip-image-caption-base',
            'bert-base-uncased',
            'all-MiniLM-L6-v2',
            'all-mpnet-base-v2'
        ]
        
        for model_name in models_to_download:
            try:
                logger.info(f"Downloading {model_name}...")
                # This would be implemented with actual model downloading
                # For now, we'll just create placeholder files
                model_dir = self.project_root / 'models' / 'pretrained' / model_name.replace('/', '_')
                model_dir.mkdir(parents=True, exist_ok=True)
                
                # Create a placeholder file
                (model_dir / 'config.json').touch()
                
            except Exception as e:
                logger.warning(f"Failed to download {model_name}: {e}")
    
    def _init_database(self):
        """Initialize database"""
        logger.info("Initializing database...")
        
        try:
            # Create SQLite database
            db_path = self.project_root / 'data' / 'fake_news_api.db'
            
            # Initialize with basic schema
            import sqlite3
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            # Create tables
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS detections (
                    id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    is_fake BOOLEAN NOT NULL,
                    confidence REAL NOT NULL,
                    reasoning TEXT,
                    features TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    processing_time REAL,
                    model_version TEXT
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS video_embeddings (
                    video_id TEXT PRIMARY KEY,
                    visual_embedding BLOB,
                    textual_embedding BLOB,
                    audio_embedding BLOB,
                    metadata TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    file_hash TEXT
                )
            ''')
            
            conn.commit()
            conn.close()
            
            logger.info("Database initialized successfully")
            
        except Exception as e:
            raise RuntimeError(f"Failed to initialize database: {e}")
    
    def _setup_monitoring(self):
        """Setup monitoring configuration"""
        logger.info("Setting up monitoring...")
        
        # Create Prometheus configuration
        prometheus_config = {
            'global': {
                'scrape_interval': '15s',
                'evaluation_interval': '15s'
            },
            'scrape_configs': [
                {
                    'job_name': 'fake-news-api',
                    'static_configs': [{'targets': ['api:8000']}],
                    'metrics_path': '/metrics/prometheus',
                    'scrape_interval': '30s'
                }
            ]
        }
        
        prometheus_file = self.project_root / 'monitoring' / 'prometheus.yml'
        with open(prometheus_file, 'w') as f:
            yaml.dump(prometheus_config, f, default_flow_style=False)
        
        # Create Grafana dashboard configuration
        grafana_dashboard = {
            'dashboard': {
                'title': 'Fake News Detection Monitoring',
                'panels': [
                    {
                        'title': 'System Metrics',
                        'type': 'graph',
                        'targets': [
                            {'expr': 'cpu_usage', 'legendFormat': 'CPU %'},
                            {'expr': 'memory_usage', 'legendFormat': 'Memory %'}
                        ]
                    }
                ]
            }
        }
        
        dashboard_file = self.project_root / 'monitoring' / 'grafana' / 'dashboards' / 'main.json'
        with open(dashboard_file, 'w') as f:
            json.dump(grafana_dashboard, f, indent=2)
        
        logger.info("Monitoring setup completed")
    
    def _create_env_file(self):
        """Create environment configuration file"""
        logger.info("Creating environment file...")
        
        env_content = """# Fake News Detection System Environment Configuration

# Database Configuration
DATABASE_URL=sqlite:///./data/fake_news_api.db
REDIS_URL=redis://localhost:6379

# Model Configuration
MODEL_CACHE_DIR=./models/pretrained
MAX_VIDEO_SIZE=100MB
MAX_PROCESSING_TIME=300

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4

# Monitoring Configuration
PROMETHEUS_ENDPOINT=http://localhost:9090
GRAFANA_ENDPOINT=http://localhost:3000

# Security Configuration
JWT_SECRET=your-secret-key-change-this
TOKEN_EXPIRY=3600

# AWS Configuration (Optional)
AWS_REGION=us-east-1
AWS_ACCESS_KEY_ID=your-access-key
AWS_SECRET_ACCESS_KEY=your-secret-key

# Email Configuration (Optional)
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587
EMAIL_USER=your-email@gmail.com
EMAIL_PASSWORD=your-app-password

# Webhook Configuration (Optional)
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/YOUR/SLACK/WEBHOOK
"""
        
        env_file = self.project_root / '.env'
        with open(env_file, 'w') as f:
            f.write(env_content)
        
        logger.info("Environment file created")
    
    def _validate_installation(self):
        """Validate the installation"""
        logger.info("Validating installation...")
        
        # Check if required files exist
        required_files = [
            'requirements.txt',
            'docker-compose.yml',
            'Dockerfile',
            'api/main.py',
            'models/detector.py',
            'models/retrieval.py',
            'evaluation/framework.py',
            'monitoring/dashboard.py'
        ]
        
        missing_files = []
        for file_path in required_files:
            if not (self.project_root / file_path).exists():
                missing_files.append(file_path)
        
        if missing_files:
            raise RuntimeError(f"Missing required files: {missing_files}")
        
        # Check if models directory exists
        models_dir = self.project_root / 'models' / 'pretrained'
        if not models_dir.exists():
            logger.warning("Models directory not found")
        
        # Check if database exists
        db_path = self.project_root / 'data' / 'fake_news_api.db'
        if not db_path.exists():
            logger.warning("Database not found")
        
        logger.info("Installation validation completed")
    
    def _print_next_steps(self):
        """Print next steps for the user"""
        print("\n" + "="*60)
        print("🎉 SETUP COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\nNext steps:")
        print("1. Start the services:")
        print("   docker-compose up -d")
        print("\n2. Check service status:")
        print("   docker-compose ps")
        print("\n3. Access the API:")
        print("   http://localhost:8000")
        print("\n4. View API documentation:")
        print("   http://localhost:8000/docs")
        print("\n5. Start monitoring dashboard:")
        print("   cd monitoring && streamlit run dashboard.py")
        print("\n6. Access Grafana dashboard:")
        print("   http://localhost:3000 (admin/admin)")
        print("\n7. Test the system:")
        print("   python scripts/test_system.py")
        print("\nFor more information, see README.md")
        print("="*60)

def main():
    """Main setup function"""
    parser = argparse.ArgumentParser(description='Setup Fake News Detection System')
    parser.add_argument('--config', default='config/setup_config.yaml',
                       help='Configuration file path')
    parser.add_argument('--skip-models', action='store_true',
                       help='Skip model downloading')
    parser.add_argument('--skip-database', action='store_true',
                       help='Skip database initialization')
    parser.add_argument('--skip-monitoring', action='store_true',
                       help='Skip monitoring setup')
    
    args = parser.parse_args()
    
    # Create setup manager
    setup_manager = SetupManager(args.config)
    
    # Prepare options
    options = {
        'download_models': not args.skip_models,
        'init_database': not args.skip_database,
        'setup_monitoring': not args.skip_monitoring,
        'create_directories': True,
        'install_dependencies': True
    }
    
    # Run setup
    setup_manager.run_setup(options)

if __name__ == "__main__":
    main()

