#!/usr/bin/env python3
"""
Simple test script for the Fake News Detection API
"""

import requests
import json
import time

def test_api():
    """Test the API endpoints"""
    base_url = "http://localhost:8000"
    
    print("Testing Fake News Detection API...")
    print("=" * 50)
    
    # Test 1: Health Check
    print("1. Testing Health Check...")
    try:
        response = requests.get(f"{base_url}/health", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print(f"   SUCCESS: Health Status: {data['status']}")
            print(f"   SUCCESS: Model Status: {data['model_status']}")
            print(f"   SUCCESS: Database Status: {data['database_status']}")
        else:
            print(f"   FAILED: Health check failed: {response.status_code}")
    except Exception as e:
        print(f"   ERROR: Health check error: {e}")
    
    print()
    
    # Test 2: Root endpoint
    print("2. Testing Root Endpoint...")
    try:
        response = requests.get(f"{base_url}/", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print(f"   SUCCESS: API Message: {data['message']}")
            print(f"   SUCCESS: Version: {data['version']}")
        else:
            print(f"   FAILED: Root endpoint failed: {response.status_code}")
    except Exception as e:
        print(f"   ERROR: Root endpoint error: {e}")
    
    print()
    
    # Test 3: Metrics endpoint
    print("3. Testing Metrics Endpoint...")
    try:
        response = requests.get(f"{base_url}/metrics", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print(f"   SUCCESS: Total Detections: {data['total_detections']}")
            print(f"   SUCCESS: Average Confidence: {data['average_confidence']:.3f}")
        else:
            print(f"   FAILED: Metrics endpoint failed: {response.status_code}")
    except Exception as e:
        print(f"   ERROR: Metrics endpoint error: {e}")
    
    print()
    print("=" * 50)
    print("API Testing Complete!")
    print()
    print("Next Steps:")
    print("1. Visit http://localhost:8000/docs for interactive API documentation")
    print("2. Upload a video file to test detection")
    print("3. Check the monitoring dashboard")
    print("4. Explore the evaluation framework")

if __name__ == "__main__":
    test_api()