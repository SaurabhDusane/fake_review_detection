#!/usr/bin/env python3
"""
Test script for Fake News Detection System
Comprehensive testing of all system components
"""

import os
import sys
import requests
import time
import json
import logging
from pathlib import Path
import argparse
from typing import Dict, List, Any
import tempfile
import cv2
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SystemTester:
    """Comprehensive system testing"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.test_results = {}
        
    def run_all_tests(self) -> Dict[str, Any]:
        """Run all system tests"""
        logger.info("Starting comprehensive system tests...")
        
        tests = [
            ("Health Check", self.test_health_check),
            ("API Endpoints", self.test_api_endpoints),
            ("Video Detection", self.test_video_detection),
            ("Batch Processing", self.test_batch_processing),
            ("Similar Videos", self.test_similar_videos),
            ("Metrics", self.test_metrics),
            ("Error Handling", self.test_error_handling),
            ("Performance", self.test_performance)
        ]
        
        for test_name, test_func in tests:
            try:
                logger.info(f"Running {test_name}...")
                result = test_func()
                self.test_results[test_name] = {
                    'status': 'PASSED',
                    'result': result
                }
                logger.info(f"✅ {test_name}: PASSED")
            except Exception as e:
                self.test_results[test_name] = {
                    'status': 'FAILED',
                    'error': str(e)
                }
                logger.error(f"❌ {test_name}: FAILED - {e}")
        
        return self.test_results
    
    def test_health_check(self) -> Dict[str, Any]:
        """Test health check endpoint"""
        response = requests.get(f"{self.base_url}/health", timeout=10)
        response.raise_for_status()
        
        data = response.json()
        assert data['status'] == 'healthy'
        assert 'timestamp' in data
        assert 'model_status' in data
        
        return {
            'response_time': response.elapsed.total_seconds(),
            'status': data['status'],
            'model_status': data['model_status']
        }
    
    def test_api_endpoints(self) -> Dict[str, Any]:
        """Test all API endpoints"""
        endpoints = [
            ("/", "GET"),
            ("/health", "GET"),
            ("/metrics", "GET"),
            ("/metrics/prometheus", "GET"),
            ("/detections", "GET")
        ]
        
        results = {}
        
        for endpoint, method in endpoints:
            try:
                if method == "GET":
                    response = requests.get(f"{self.base_url}{endpoint}", timeout=10)
                else:
                    response = requests.post(f"{self.base_url}{endpoint}", timeout=10)
                
                results[endpoint] = {
                    'status_code': response.status_code,
                    'response_time': response.elapsed.total_seconds(),
                    'success': response.status_code < 400
                }
                
            except Exception as e:
                results[endpoint] = {
                    'error': str(e),
                    'success': False
                }
        
        return results
    
    def test_video_detection(self) -> Dict[str, Any]:
        """Test video detection functionality"""
        # Create a test video
        test_video_path = self._create_test_video()
        
        try:
            # Test file upload
            with open(test_video_path, 'rb') as f:
                files = {'file': ('test_video.mp4', f, 'video/mp4')}
                data = {
                    'metadata': json.dumps({
                        'title': 'Test Video',
                        'source': 'test_source',
                        'category': 'test'
                    }),
                    'include_similar_videos': 'true'
                }
                
                response = requests.post(
                    f"{self.base_url}/detect",
                    files=files,
                    data=data,
                    timeout=60
                )
            
            response.raise_for_status()
            result = response.json()
            
            # Validate response structure
            required_fields = [
                'detection_id', 'video_id', 'is_fake', 'confidence',
                'reasoning', 'features', 'processing_time', 'timestamp'
            ]
            
            for field in required_fields:
                assert field in result, f"Missing field: {field}"
            
            # Validate data types
            assert isinstance(result['is_fake'], bool)
            assert isinstance(result['confidence'], (int, float))
            assert 0 <= result['confidence'] <= 1
            assert isinstance(result['processing_time'], (int, float))
            assert result['processing_time'] > 0
            
            return {
                'detection_id': result['detection_id'],
                'is_fake': result['is_fake'],
                'confidence': result['confidence'],
                'processing_time': result['processing_time'],
                'features': result['features']
            }
            
        finally:
            # Cleanup test video
            os.unlink(test_video_path)
    
    def test_batch_processing(self) -> Dict[str, Any]:
        """Test batch processing functionality"""
        # Create test video URLs (using local files for testing)
        test_videos = [
            self._create_test_video(),
            self._create_test_video()
        ]
        
        try:
            # Test batch detection
            batch_data = {
                'video_urls': [
                    f"file://{test_videos[0]}",
                    f"file://{test_videos[1]}"
                ],
                'metadata': [
                    {'source': 'test1', 'category': 'news'},
                    {'source': 'test2', 'category': 'entertainment'}
                ],
                'include_similar_videos': True
            }
            
            response = requests.post(
                f"{self.base_url}/detect-batch",
                json=batch_data,
                timeout=120
            )
            
            response.raise_for_status()
            result = response.json()
            
            # Validate batch response
            assert 'batch_id' in result
            assert 'results' in result
            assert 'total_processed' in result
            assert 'total_fake' in result
            assert 'processing_time' in result
            
            assert len(result['results']) == 2
            assert result['total_processed'] == 2
            
            return {
                'batch_id': result['batch_id'],
                'total_processed': result['total_processed'],
                'total_fake': result['total_fake'],
                'processing_time': result['processing_time'],
                'results_count': len(result['results'])
            }
            
        finally:
            # Cleanup test videos
            for video_path in test_videos:
                os.unlink(video_path)
    
    def test_similar_videos(self) -> Dict[str, Any]:
        """Test similar video search functionality"""
        test_video_path = self._create_test_video()
        
        try:
            with open(test_video_path, 'rb') as f:
                files = {'file': ('query_video.mp4', f, 'video/mp4')}
                data = {
                    'k': '5',
                    'threshold': '0.7'
                }
                
                response = requests.post(
                    f"{self.base_url}/similar-videos",
                    files=files,
                    data=data,
                    timeout=60
                )
            
            response.raise_for_status()
            result = response.json()
            
            # Validate response
            assert 'query_video' in result
            assert 'similar_videos' in result
            assert 'total_found' in result
            
            return {
                'query_video': result['query_video'],
                'total_found': result['total_found'],
                'similar_videos_count': len(result['similar_videos'])
            }
            
        finally:
            os.unlink(test_video_path)
    
    def test_metrics(self) -> Dict[str, Any]:
        """Test metrics endpoints"""
        # Test regular metrics
        response = requests.get(f"{self.base_url}/metrics", timeout=10)
        response.raise_for_status()
        metrics = response.json()
        
        # Test Prometheus metrics
        response_prom = requests.get(f"{self.base_url}/metrics/prometheus", timeout=10)
        response_prom.raise_for_status()
        
        # Validate metrics structure
        required_fields = [
            'total_detections', 'fake_detections', 'real_detections',
            'average_confidence', 'average_processing_time'
        ]
        
        for field in required_fields:
            assert field in metrics, f"Missing metric field: {field}"
        
        return {
            'metrics_response_time': response.elapsed.total_seconds(),
            'prometheus_response_time': response_prom.elapsed.total_seconds(),
            'total_detections': metrics['total_detections'],
            'average_confidence': metrics['average_confidence']
        }
    
    def test_error_handling(self) -> Dict[str, Any]:
        """Test error handling"""
        error_tests = [
            {
                'name': 'Invalid file type',
                'endpoint': '/detect',
                'files': {'file': ('test.txt', b'Hello World', 'text/plain')},
                'expected_status': 400
            },
            {
                'name': 'Missing file',
                'endpoint': '/detect',
                'data': {'metadata': '{"test": "data"}'},
                'expected_status': 422
            },
            {
                'name': 'Invalid JSON metadata',
                'endpoint': '/detect',
                'files': {'file': ('test.mp4', b'fake video data', 'video/mp4')},
                'data': {'metadata': 'invalid json'},
                'expected_status': 400
            }
        ]
        
        results = {}
        
        for test in error_tests:
            try:
                if 'files' in test:
                    response = requests.post(
                        f"{self.base_url}{test['endpoint']}",
                        files=test.get('files', {}),
                        data=test.get('data', {}),
                        timeout=10
                    )
                else:
                    response = requests.post(
                        f"{self.base_url}{test['endpoint']}",
                        json=test.get('data', {}),
                        timeout=10
                    )
                
                results[test['name']] = {
                    'status_code': response.status_code,
                    'expected_status': test['expected_status'],
                    'success': response.status_code == test['expected_status']
                }
                
            except Exception as e:
                results[test['name']] = {
                    'error': str(e),
                    'success': False
                }
        
        return results
    
    def test_performance(self) -> Dict[str, Any]:
        """Test system performance"""
        # Test concurrent requests
        import concurrent.futures
        import threading
        
        def make_request():
            test_video_path = self._create_test_video()
            try:
                with open(test_video_path, 'rb') as f:
                    files = {'file': ('perf_test.mp4', f, 'video/mp4')}
                    response = requests.post(
                        f"{self.base_url}/detect",
                        files=files,
                        timeout=60
                    )
                return {
                    'status_code': response.status_code,
                    'response_time': response.elapsed.total_seconds(),
                    'success': response.status_code == 200
                }
            finally:
                os.unlink(test_video_path)
        
        # Run concurrent requests
        num_requests = 5
        start_time = time.time()
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_requests) as executor:
            futures = [executor.submit(make_request) for _ in range(num_requests)]
            results = [future.result() for future in concurrent.futures.as_completed(futures)]
        
        total_time = time.time() - start_time
        
        # Calculate performance metrics
        successful_requests = sum(1 for r in results if r['success'])
        avg_response_time = sum(r['response_time'] for r in results) / len(results)
        throughput = successful_requests / total_time
        
        return {
            'total_requests': num_requests,
            'successful_requests': successful_requests,
            'total_time': total_time,
            'average_response_time': avg_response_time,
            'throughput': throughput,
            'success_rate': successful_requests / num_requests
        }
    
    def _create_test_video(self) -> str:
        """Create a test video file"""
        # Create a temporary video file
        temp_file = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
        temp_file.close()
        
        # Create a simple test video using OpenCV
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(temp_file.name, fourcc, 20.0, (640, 480))
        
        # Write some frames
        for i in range(60):  # 3 seconds at 20 fps
            frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            out.write(frame)
        
        out.release()
        
        return temp_file.name
    
    def generate_report(self) -> str:
        """Generate test report"""
        report = []
        report.append("="*60)
        report.append("FAKE NEWS DETECTION SYSTEM - TEST REPORT")
        report.append("="*60)
        report.append(f"Test Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Base URL: {self.base_url}")
        report.append("")
        
        # Summary
        total_tests = len(self.test_results)
        passed_tests = sum(1 for result in self.test_results.values() if result['status'] == 'PASSED')
        failed_tests = total_tests - passed_tests
        
        report.append("SUMMARY:")
        report.append(f"Total Tests: {total_tests}")
        report.append(f"Passed: {passed_tests}")
        report.append(f"Failed: {failed_tests}")
        report.append(f"Success Rate: {passed_tests/total_tests*100:.1f}%")
        report.append("")
        
        # Detailed results
        report.append("DETAILED RESULTS:")
        report.append("-" * 40)
        
        for test_name, result in self.test_results.items():
            status_icon = "✅" if result['status'] == 'PASSED' else "❌"
            report.append(f"{status_icon} {test_name}: {result['status']}")
            
            if result['status'] == 'FAILED':
                report.append(f"   Error: {result['error']}")
            else:
                # Add key metrics if available
                if 'response_time' in result['result']:
                    report.append(f"   Response Time: {result['result']['response_time']:.3f}s")
                if 'processing_time' in result['result']:
                    report.append(f"   Processing Time: {result['result']['processing_time']:.3f}s")
            
            report.append("")
        
        report.append("="*60)
        
        return "\n".join(report)

def main():
    """Main test function"""
    parser = argparse.ArgumentParser(description='Test Fake News Detection System')
    parser.add_argument('--url', default='http://localhost:8000',
                       help='Base URL of the API')
    parser.add_argument('--output', default='test_report.txt',
                       help='Output file for test report')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Create tester
    tester = SystemTester(args.url)
    
    try:
        # Run all tests
        results = tester.run_all_tests()
        
        # Generate report
        report = tester.generate_report()
        
        # Print report
        print(report)
        
        # Save report
        with open(args.output, 'w') as f:
            f.write(report)
        
        logger.info(f"Test report saved to {args.output}")
        
        # Exit with appropriate code
        failed_tests = sum(1 for result in results.values() if result['status'] == 'FAILED')
        sys.exit(failed_tests)
        
    except Exception as e:
        logger.error(f"Test execution failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

