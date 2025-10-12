"""
Monitoring Dashboard for Model Performance and Reliability
Real-time monitoring system with Grafana integration and alerting
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import sqlite3
import sqlalchemy
from sqlalchemy import create_engine, text
import redis
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import asyncio
import aiohttp
import time
import psutil
import GPUtil
from dataclasses import dataclass
import yaml
from pathlib import Path
import requests
from prometheus_client import CollectorRegistry, REGISTRY, generate_latest
import threading
import queue
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SystemMetrics:
    """System performance metrics"""
    cpu_usage: float
    memory_usage: float
    gpu_usage: float
    disk_usage: float
    network_io: Dict[str, float]
    timestamp: str

@dataclass
class ModelMetrics:
    """Model performance metrics"""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    inference_time: float
    throughput: float
    error_rate: float
    confidence_score: float
    timestamp: str

@dataclass
class AlertRule:
    """Alert rule configuration"""
    name: str
    metric: str
    threshold: float
    operator: str  # '>', '<', '>=', '<=', '=='
    severity: str  # 'low', 'medium', 'high', 'critical'
    enabled: bool = True

class MetricsCollector:
    """Collect system and model metrics"""
    
    def __init__(self, 
                 database_url: str = "sqlite:///./fake_news_api.db",
                 redis_url: str = "redis://localhost:6379"):
        self.database_url = database_url
        self.redis_url = redis_url
        self.engine = create_engine(database_url)
        self.redis_client = redis.from_url(redis_url, decode_responses=True)
        
        # Metrics storage
        self.system_metrics_history = []
        self.model_metrics_history = []
        
        # Collection interval
        self.collection_interval = 30  # seconds
        
    def collect_system_metrics(self) -> SystemMetrics:
        """Collect system performance metrics"""
        try:
            # CPU usage
            cpu_usage = psutil.cpu_percent(interval=1)
            
            # Memory usage
            memory = psutil.virtual_memory()
            memory_usage = memory.percent
            
            # GPU usage
            gpu_usage = 0.0
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu_usage = gpus[0].load * 100
            except:
                pass
            
            # Disk usage
            disk = psutil.disk_usage('/')
            disk_usage = (disk.used / disk.total) * 100
            
            # Network I/O
            network = psutil.net_io_counters()
            network_io = {
                'bytes_sent': network.bytes_sent,
                'bytes_recv': network.bytes_recv,
                'packets_sent': network.packets_sent,
                'packets_recv': network.packets_recv
            }
            
            return SystemMetrics(
                cpu_usage=cpu_usage,
                memory_usage=memory_usage,
                gpu_usage=gpu_usage,
                disk_usage=disk_usage,
                network_io=network_io,
                timestamp=datetime.now().isoformat()
            )
            
        except Exception as e:
            logger.error(f"Failed to collect system metrics: {e}")
            return SystemMetrics(0, 0, 0, 0, {}, datetime.now().isoformat())
    
    def collect_model_metrics(self) -> ModelMetrics:
        """Collect model performance metrics"""
        try:
            # Query database for recent model performance
            query = """
            SELECT 
                AVG(CASE WHEN is_fake = 1 THEN 1.0 ELSE 0.0 END) as accuracy_estimate,
                AVG(confidence) as avg_confidence,
                AVG(processing_time) as avg_inference_time,
                COUNT(*) as total_predictions,
                COUNT(CASE WHEN processing_time > 10 THEN 1 END) as slow_predictions
            FROM detections 
            WHERE timestamp >= datetime('now', '-1 hour')
            """
            
            with self.engine.connect() as conn:
                result = conn.execute(text(query)).fetchone()
                
                if result:
                    accuracy_estimate = result[0] or 0.0
                    avg_confidence = result[1] or 0.0
                    avg_inference_time = result[2] or 0.0
                    total_predictions = result[3] or 0
                    slow_predictions = result[4] or 0
                    
                    # Calculate derived metrics
                    throughput = total_predictions / 3600  # predictions per second
                    error_rate = slow_predictions / total_predictions if total_predictions > 0 else 0
                    
                    # Placeholder for precision, recall, f1 (would need ground truth)
                    precision = 0.85
                    recall = 0.82
                    f1_score = 0.83
                    
                    return ModelMetrics(
                        accuracy=accuracy_estimate,
                        precision=precision,
                        recall=recall,
                        f1_score=f1_score,
                        inference_time=avg_inference_time,
                        throughput=throughput,
                        error_rate=error_rate,
                        confidence_score=avg_confidence,
                        timestamp=datetime.now().isoformat()
                    )
                else:
                    return self._get_default_model_metrics()
                    
        except Exception as e:
            logger.error(f"Failed to collect model metrics: {e}")
            return self._get_default_model_metrics()
    
    def _get_default_model_metrics(self) -> ModelMetrics:
        """Return default model metrics when collection fails"""
        return ModelMetrics(
            accuracy=0.0,
            precision=0.0,
            recall=0.0,
            f1_score=0.0,
            inference_time=0.0,
            throughput=0.0,
            error_rate=0.0,
            confidence_score=0.0,
            timestamp=datetime.now().isoformat()
        )
    
    def start_continuous_collection(self):
        """Start continuous metrics collection"""
        def collect_loop():
            while True:
                try:
                    # Collect metrics
                    system_metrics = self.collect_system_metrics()
                    model_metrics = self.collect_model_metrics()
                    
                    # Store in history
                    self.system_metrics_history.append(system_metrics)
                    self.model_metrics_history.append(model_metrics)
                    
                    # Keep only last 1000 entries
                    if len(self.system_metrics_history) > 1000:
                        self.system_metrics_history = self.system_metrics_history[-1000:]
                    if len(self.model_metrics_history) > 1000:
                        self.model_metrics_history = self.model_metrics_history[-1000:]
                    
                    # Store in Redis for real-time access
                    self.redis_client.setex(
                        "system_metrics", 
                        300,  # 5 minutes TTL
                        json.dumps(system_metrics.__dict__)
                    )
                    self.redis_client.setex(
                        "model_metrics", 
                        300,  # 5 minutes TTL
                        json.dumps(model_metrics.__dict__)
                    )
                    
                    time.sleep(self.collection_interval)
                    
                except Exception as e:
                    logger.error(f"Error in continuous collection: {e}")
                    time.sleep(self.collection_interval)
        
        # Start collection thread
        collection_thread = threading.Thread(target=collect_loop, daemon=True)
        collection_thread.start()
        logger.info("Started continuous metrics collection")

class AlertManager:
    """Alert management system"""
    
    def __init__(self, 
                 email_config: Optional[Dict] = None,
                 webhook_url: Optional[str] = None):
        self.email_config = email_config
        self.webhook_url = webhook_url
        self.alert_rules = []
        self.alert_history = []
        self._load_default_rules()
    
    def _load_default_rules(self):
        """Load default alert rules"""
        default_rules = [
            AlertRule("High CPU Usage", "cpu_usage", 80.0, ">", "high"),
            AlertRule("High Memory Usage", "memory_usage", 85.0, ">", "high"),
            AlertRule("High GPU Usage", "gpu_usage", 90.0, ">", "medium"),
            AlertRule("Low Model Accuracy", "accuracy", 0.7, "<", "critical"),
            AlertRule("High Error Rate", "error_rate", 0.1, ">", "high"),
            AlertRule("Slow Inference", "inference_time", 5.0, ">", "medium"),
            AlertRule("Low Throughput", "throughput", 0.1, "<", "medium"),
            AlertRule("Low Confidence", "confidence_score", 0.5, "<", "medium"),
        ]
        
        self.alert_rules = default_rules
    
    def check_alerts(self, metrics: Dict[str, Any]):
        """Check metrics against alert rules"""
        triggered_alerts = []
        
        for rule in self.alert_rules:
            if not rule.enabled:
                continue
            
            metric_value = metrics.get(rule.metric)
            if metric_value is None:
                continue
            
            # Check condition
            triggered = False
            if rule.operator == ">":
                triggered = metric_value > rule.threshold
            elif rule.operator == "<":
                triggered = metric_value < rule.threshold
            elif rule.operator == ">=":
                triggered = metric_value >= rule.threshold
            elif rule.operator == "<=":
                triggered = metric_value <= rule.threshold
            elif rule.operator == "==":
                triggered = metric_value == rule.threshold
            
            if triggered:
                alert = {
                    'rule_name': rule.name,
                    'metric': rule.metric,
                    'value': metric_value,
                    'threshold': rule.threshold,
                    'severity': rule.severity,
                    'timestamp': datetime.now().isoformat(),
                    'message': f"{rule.name}: {metric_value} {rule.operator} {rule.threshold}"
                }
                
                triggered_alerts.append(alert)
                self.alert_history.append(alert)
                
                # Send alert
                self._send_alert(alert)
        
        return triggered_alerts
    
    def _send_alert(self, alert: Dict[str, Any]):
        """Send alert notification"""
        try:
            # Send email alert
            if self.email_config:
                self._send_email_alert(alert)
            
            # Send webhook alert
            if self.webhook_url:
                self._send_webhook_alert(alert)
            
            logger.info(f"Alert sent: {alert['message']}")
            
        except Exception as e:
            logger.error(f"Failed to send alert: {e}")
    
    def _send_email_alert(self, alert: Dict[str, Any]):
        """Send email alert"""
        if not self.email_config:
            return
        
        try:
            msg = MIMEMultipart()
            msg['From'] = self.email_config['from_email']
            msg['To'] = self.email_config['to_email']
            msg['Subject'] = f"Alert: {alert['rule_name']} - {alert['severity'].upper()}"
            
            body = f"""
            Alert Details:
            Rule: {alert['rule_name']}
            Metric: {alert['metric']}
            Value: {alert['value']}
            Threshold: {alert['threshold']}
            Severity: {alert['severity']}
            Timestamp: {alert['timestamp']}
            
            Message: {alert['message']}
            """
            
            msg.attach(MIMEText(body, 'plain'))
            
            server = smtplib.SMTP(self.email_config['smtp_server'], self.email_config['smtp_port'])
            server.starttls()
            server.login(self.email_config['from_email'], self.email_config['password'])
            server.send_message(msg)
            server.quit()
            
        except Exception as e:
            logger.error(f"Failed to send email alert: {e}")
    
    def _send_webhook_alert(self, alert: Dict[str, Any]):
        """Send webhook alert"""
        if not self.webhook_url:
            return
        
        try:
            payload = {
                'text': f"🚨 {alert['severity'].upper()} Alert",
                'attachments': [{
                    'color': self._get_severity_color(alert['severity']),
                    'fields': [
                        {'title': 'Rule', 'value': alert['rule_name'], 'short': True},
                        {'title': 'Metric', 'value': alert['metric'], 'short': True},
                        {'title': 'Value', 'value': str(alert['value']), 'short': True},
                        {'title': 'Threshold', 'value': str(alert['threshold']), 'short': True},
                        {'title': 'Timestamp', 'value': alert['timestamp'], 'short': False}
                    ]
                }]
            }
            
            response = requests.post(self.webhook_url, json=payload, timeout=10)
            response.raise_for_status()
            
        except Exception as e:
            logger.error(f"Failed to send webhook alert: {e}")
    
    def _get_severity_color(self, severity: str) -> str:
        """Get color for severity level"""
        colors = {
            'low': '#36a64f',
            'medium': '#ff9500',
            'high': '#ff0000',
            'critical': '#8b0000'
        }
        return colors.get(severity, '#36a64f')

class MonitoringDashboard:
    """Streamlit-based monitoring dashboard"""
    
    def __init__(self, 
                 metrics_collector: MetricsCollector,
                 alert_manager: AlertManager):
        self.metrics_collector = metrics_collector
        self.alert_manager = alert_manager
        
        # Configure Streamlit page
        st.set_page_config(
            page_title="Fake News Detection Monitoring",
            page_icon="🔍",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    
    def run_dashboard(self):
        """Run the monitoring dashboard"""
        
        # Title
        st.title("🔍 Fake News Detection System - Monitoring Dashboard")
        
        # Sidebar
        self._create_sidebar()
        
        # Main content
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Overview", 
            "🖥️ System Metrics", 
            "🤖 Model Performance", 
            "🚨 Alerts", 
            "📈 Historical Data"
        ])
        
        with tab1:
            self._create_overview_tab()
        
        with tab2:
            self._create_system_metrics_tab()
        
        with tab3:
            self._create_model_performance_tab()
        
        with tab4:
            self._create_alerts_tab()
        
        with tab5:
            self._create_historical_data_tab()
    
    def _create_sidebar(self):
        """Create sidebar controls"""
        st.sidebar.title("Dashboard Controls")
        
        # Time range selector
        time_range = st.sidebar.selectbox(
            "Time Range",
            ["Last Hour", "Last 6 Hours", "Last 24 Hours", "Last Week"],
            index=1
        )
        
        # Refresh interval
        refresh_interval = st.sidebar.slider(
            "Refresh Interval (seconds)",
            min_value=10,
            max_value=300,
            value=30,
            step=10
        )
        
        # Auto-refresh toggle
        auto_refresh = st.sidebar.checkbox("Auto Refresh", value=True)
        
        if auto_refresh:
            time.sleep(refresh_interval)
            st.rerun()
        
        # Alert settings
        st.sidebar.subheader("Alert Settings")
        alert_enabled = st.sidebar.checkbox("Enable Alerts", value=True)
        
        if alert_enabled:
            severity_filter = st.sidebar.multiselect(
                "Severity Filter",
                ["low", "medium", "high", "critical"],
                default=["high", "critical"]
            )
    
    def _create_overview_tab(self):
        """Create overview tab"""
        st.header("System Overview")
        
        # Get current metrics
        try:
            system_metrics_json = self.metrics_collector.redis_client.get("system_metrics")
            model_metrics_json = self.metrics_collector.redis_client.get("model_metrics")
            
            if system_metrics_json and model_metrics_json:
                system_metrics = json.loads(system_metrics_json)
                model_metrics = json.loads(model_metrics_json)
                
                # Key metrics cards
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        "System Health",
                        f"{100 - system_metrics['cpu_usage']:.1f}%",
                        delta=f"-{system_metrics['cpu_usage']:.1f}% CPU"
                    )
                
                with col2:
                    st.metric(
                        "Model Accuracy",
                        f"{model_metrics['accuracy']:.3f}",
                        delta=f"{model_metrics['confidence_score']:.3f} Confidence"
                    )
                
                with col3:
                    st.metric(
                        "Throughput",
                        f"{model_metrics['throughput']:.2f}",
                        delta=f"{model_metrics['inference_time']:.2f}s Avg Time"
                    )
                
                with col4:
                    st.metric(
                        "Error Rate",
                        f"{model_metrics['error_rate']:.3f}",
                        delta=f"{len(self.alert_manager.alert_history)} Alerts"
                    )
                
                # System status indicators
                st.subheader("System Status")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    # CPU Status
                    cpu_color = "green" if system_metrics['cpu_usage'] < 70 else "orange" if system_metrics['cpu_usage'] < 90 else "red"
                    st.markdown(f"**CPU Usage:** :{cpu_color}[{system_metrics['cpu_usage']:.1f}%]")
                
                with col2:
                    # Memory Status
                    memory_color = "green" if system_metrics['memory_usage'] < 70 else "orange" if system_metrics['memory_usage'] < 90 else "red"
                    st.markdown(f"**Memory Usage:** :{memory_color}[{system_metrics['memory_usage']:.1f}%]")
                
                with col3:
                    # GPU Status
                    gpu_color = "green" if system_metrics['gpu_usage'] < 70 else "orange" if system_metrics['gpu_usage'] < 90 else "red"
                    st.markdown(f"**GPU Usage:** :{gpu_color}[{system_metrics['gpu_usage']:.1f}%]")
                
            else:
                st.warning("No metrics data available")
                
        except Exception as e:
            st.error(f"Error loading metrics: {e}")
    
    def _create_system_metrics_tab(self):
        """Create system metrics tab"""
        st.header("System Performance Metrics")
        
        if self.metrics_collector.system_metrics_history:
            # Convert to DataFrame
            df = pd.DataFrame([m.__dict__ for m in self.metrics_collector.system_metrics_history])
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # CPU and Memory usage
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=['CPU Usage', 'Memory Usage', 'GPU Usage', 'Disk Usage'],
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['cpu_usage'], name='CPU %', line=dict(color='blue')),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['memory_usage'], name='Memory %', line=dict(color='green')),
                row=1, col=2
            )
            
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['gpu_usage'], name='GPU %', line=dict(color='red')),
                row=2, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['disk_usage'], name='Disk %', line=dict(color='orange')),
                row=2, col=2
            )
            
            fig.update_layout(height=600, title_text="System Performance Over Time")
            st.plotly_chart(fig, use_container_width=True)
            
            # Network I/O
            st.subheader("Network I/O")
            network_data = df['network_io'].apply(pd.Series)
            network_data['timestamp'] = df['timestamp']
            
            fig_network = px.line(
                network_data, 
                x='timestamp', 
                y=['bytes_sent', 'bytes_recv'],
                title="Network Traffic"
            )
            st.plotly_chart(fig_network, use_container_width=True)
            
        else:
            st.warning("No system metrics data available")
    
    def _create_model_performance_tab(self):
        """Create model performance tab"""
        st.header("Model Performance Metrics")
        
        if self.metrics_collector.model_metrics_history:
            # Convert to DataFrame
            df = pd.DataFrame([m.__dict__ for m in self.metrics_collector.model_metrics_history])
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Performance metrics
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=['Accuracy', 'Precision/Recall/F1', 'Inference Time', 'Throughput'],
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['accuracy'], name='Accuracy', line=dict(color='blue')),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['precision'], name='Precision', line=dict(color='green')),
                row=1, col=2
            )
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['recall'], name='Recall', line=dict(color='red')),
                row=1, col=2
            )
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['f1_score'], name='F1 Score', line=dict(color='orange')),
                row=1, col=2
            )
            
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['inference_time'], name='Inference Time', line=dict(color='purple')),
                row=2, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['throughput'], name='Throughput', line=dict(color='brown')),
                row=2, col=2
            )
            
            fig.update_layout(height=600, title_text="Model Performance Over Time")
            st.plotly_chart(fig, use_container_width=True)
            
            # Confidence distribution
            st.subheader("Confidence Score Distribution")
            fig_conf = px.histogram(df, x='confidence_score', title="Confidence Score Distribution")
            st.plotly_chart(fig_conf, use_container_width=True)
            
        else:
            st.warning("No model metrics data available")
    
    def _create_alerts_tab(self):
        """Create alerts tab"""
        st.header("Alert Management")
        
        # Alert rules configuration
        st.subheader("Alert Rules")
        
        for i, rule in enumerate(self.alert_manager.alert_rules):
            col1, col2, col3, col4, col5 = st.columns([3, 2, 2, 2, 1])
            
            with col1:
                st.write(f"**{rule.name}**")
            
            with col2:
                st.write(f"Metric: {rule.metric}")
            
            with col3:
                st.write(f"Threshold: {rule.threshold}")
            
            with col4:
                severity_color = {
                    'low': '🟢',
                    'medium': '🟡',
                    'high': '🟠',
                    'critical': '🔴'
                }
                st.write(f"{severity_color.get(rule.severity, '⚪')} {rule.severity.title()}")
            
            with col5:
                rule.enabled = st.checkbox("", value=rule.enabled, key=f"rule_{i}")
        
        # Recent alerts
        st.subheader("Recent Alerts")
        
        if self.alert_manager.alert_history:
            alerts_df = pd.DataFrame(self.alert_manager.alert_history)
            alerts_df['timestamp'] = pd.to_datetime(alerts_df['timestamp'])
            
            # Filter by severity
            severity_filter = st.multiselect(
                "Filter by Severity",
                ["low", "medium", "high", "critical"],
                default=["high", "critical"]
            )
            
            if severity_filter:
                filtered_alerts = alerts_df[alerts_df['severity'].isin(severity_filter)]
            else:
                filtered_alerts = alerts_df
            
            # Display alerts table
            st.dataframe(
                filtered_alerts[['timestamp', 'rule_name', 'severity', 'value', 'threshold', 'message']],
                use_container_width=True
            )
            
            # Alert trends
            st.subheader("Alert Trends")
            alert_counts = filtered_alerts.groupby(['timestamp', 'severity']).size().reset_index(name='count')
            fig_alerts = px.bar(
                alert_counts, 
                x='timestamp', 
                y='count', 
                color='severity',
                title="Alert Count by Severity Over Time"
            )
            st.plotly_chart(fig_alerts, use_container_width=True)
            
        else:
            st.info("No alerts triggered recently")
    
    def _create_historical_data_tab(self):
        """Create historical data tab"""
        st.header("Historical Data Analysis")
        
        # Data export
        st.subheader("Export Data")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Export System Metrics"):
                if self.metrics_collector.system_metrics_history:
                    df = pd.DataFrame([m.__dict__ for m in self.metrics_collector.system_metrics_history])
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="Download System Metrics CSV",
                        data=csv,
                        file_name=f"system_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
        
        with col2:
            if st.button("Export Model Metrics"):
                if self.metrics_collector.model_metrics_history:
                    df = pd.DataFrame([m.__dict__ for m in self.metrics_collector.model_metrics_history])
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="Download Model Metrics CSV",
                        data=csv,
                        file_name=f"model_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
        
        # Performance summary
        st.subheader("Performance Summary")
        
        if self.metrics_collector.model_metrics_history:
            df = pd.DataFrame([m.__dict__ for m in self.metrics_collector.model_metrics_history])
            
            summary_stats = {
                'Average Accuracy': df['accuracy'].mean(),
                'Average Precision': df['precision'].mean(),
                'Average Recall': df['recall'].mean(),
                'Average F1 Score': df['f1_score'].mean(),
                'Average Inference Time': df['inference_time'].mean(),
                'Average Throughput': df['throughput'].mean(),
                'Average Error Rate': df['error_rate'].mean(),
                'Average Confidence': df['confidence_score'].mean()
            }
            
            summary_df = pd.DataFrame(list(summary_stats.items()), columns=['Metric', 'Value'])
            st.dataframe(summary_df, use_container_width=True)

class MonitoringService:
    """Main monitoring service"""
    
    def __init__(self, 
                 database_url: str = "sqlite:///./fake_news_api.db",
                 redis_url: str = "redis://localhost:6379",
                 email_config: Optional[Dict] = None,
                 webhook_url: Optional[str] = None):
        
        # Initialize components
        self.metrics_collector = MetricsCollector(database_url, redis_url)
        self.alert_manager = AlertManager(email_config, webhook_url)
        self.dashboard = MonitoringDashboard(self.metrics_collector, self.alert_manager)
        
        # Start monitoring
        self.metrics_collector.start_continuous_collection()
        
        logger.info("Monitoring service initialized")
    
    def run_dashboard(self):
        """Run the monitoring dashboard"""
        self.dashboard.run_dashboard()
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics"""
        try:
            system_metrics_json = self.metrics_collector.redis_client.get("system_metrics")
            model_metrics_json = self.metrics_collector.redis_client.get("model_metrics")
            
            metrics = {}
            if system_metrics_json:
                metrics['system'] = json.loads(system_metrics_json)
            if model_metrics_json:
                metrics['model'] = json.loads(model_metrics_json)
            
            return metrics
            
        except Exception as e:
            logger.error(f"Failed to get metrics: {e}")
            return {}
    
    def check_alerts(self):
        """Check for alerts"""
        try:
            metrics = self.get_metrics()
            if metrics:
                triggered_alerts = self.alert_manager.check_alerts(metrics.get('system', {}))
                triggered_alerts.extend(self.alert_manager.check_alerts(metrics.get('model', {})))
                return triggered_alerts
            return []
        except Exception as e:
            logger.error(f"Failed to check alerts: {e}")
            return []

# Configuration
def load_config(config_path: str = "config/monitoring_config.yaml") -> Dict[str, Any]:
    """Load monitoring configuration"""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logger.warning(f"Config file {config_path} not found, using defaults")
        return {}

# Main execution
if __name__ == "__main__":
    # Load configuration
    config = load_config()
    
    # Initialize monitoring service
    monitoring_service = MonitoringService(
        database_url=config.get('database_url', "sqlite:///./fake_news_api.db"),
        redis_url=config.get('redis_url', "redis://localhost:6379"),
        email_config=config.get('email_config'),
        webhook_url=config.get('webhook_url')
    )
    
    # Run dashboard
    monitoring_service.run_dashboard()

