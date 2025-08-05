#!/usr/bin/env python3
"""
Image Classification with SGLang Qwen2.5-VL - Advanced Learning Guide
====================================================================

🎓 ADVANCED LEARNING OBJECTIVES:
This is the most comprehensive example demonstrating production-ready patterns:
1. GPU TENSOR PARALLELISM: Distributing models across multiple GPUs
2. DATA PARALLELISM: Processing multiple images simultaneously  
3. STRUCTURED OUTPUTS: Using Pydantic for type-safe responses
4. PERFORMANCE MONITORING: Real-time GPU utilization tracking
5. BATCH PROCESSING: Efficient handling of large image datasets
6. PRODUCTION PATTERNS: Error handling, logging, and resource management

🔍 WHAT IS TENSOR PARALLELISM?
Tensor Parallelism (TP) splits a large model across multiple GPUs:
- Each GPU holds part of the model weights
- Forward passes are computed across all GPUs
- Enables using models larger than single GPU memory
- Reduces per-GPU memory usage but increases communication overhead

🔍 WHAT IS DATA PARALLELISM?  
Data Parallelism (DP) processes multiple inputs simultaneously:
- Same model processes different images concurrently
- Each worker handles independent classification tasks
- Scales throughput linearly with worker count
- No communication overhead between workers

🏗️ COMBINED ARCHITECTURE:
TENSOR PARALLEL (Model Distribution):
┌─────────────┐  ┌─────────────┐
│   GPU 0     │  │   GPU 1     │
│ Model Part A│  │ Model Part B│
└─────────────┘  └─────────────┘
        ↕ Model Communication ↕

DATA PARALLEL (Request Processing):
Worker 1 → [Image A] → [Classification A]
Worker 2 → [Image B] → [Classification B]  
Worker 3 → [Image C] → [Classification C]
Worker 4 → [Image D] → [Classification D]

💡 WHY THIS APPROACH?
- Handle larger models (tensor parallel)
- Process more images faster (data parallel)
- Better GPU utilization
- Production-ready scalability

Prerequisites:
- Multiple GPUs for tensor parallelism (recommended: 2+ GPUs)
- SGLang with multimodal support  
- Understanding of parallel computing concepts
- Python concurrent programming knowledge
"""

# ================================================================================================
# ADVANCED IMPORTS FOR PARALLEL PROCESSING
# ================================================================================================

import os        # Operating system interface
import sys       # System-specific parameters and functions
import json      # JSON data handling for structured outputs
import time      # Timing and performance measurement
import asyncio   # Asynchronous programming (future enhancement)
import threading # Thread-based parallelism for monitoring
import subprocess# Process management
from pathlib import Path  # Object-oriented path handling

# 📊 TYPE SYSTEM & DATA STRUCTURES
from typing import List, Dict, Any, Optional, Union, Tuple
from dataclasses import dataclass

# ⚡ PARALLEL PROCESSING
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import multiprocessing as mp

# 🌐 EXTERNAL LIBRARIES
import requests                # HTTP requests for image downloading
import numpy as np            # Numerical computing for statistics

# 🖼️ IMAGE PROCESSING
from PIL import Image         # Python Imaging Library

# 📋 STRUCTURED DATA VALIDATION
from pydantic import BaseModel, Field  # 📚 CRITICAL: Type-safe structured outputs

# 🌐 API CLIENT
from openai import OpenAI     # OpenAI client for SGLang communication

# 💡 LEARNING: Import Strategy
# We import specific tools for specific purposes:
# - concurrent.futures: Thread/process-based parallelism
# - pydantic: Runtime type validation and structured outputs
# - numpy: High-performance numerical operations
# - dataclasses: Lightweight data containers

# 🖥️ GPU MONITORING (OPTIONAL BUT RECOMMENDED)
try:
    import GPUtil   # GPU utilization monitoring
    import psutil   # System and process monitoring
    GPU_MONITORING = True
    print("✅ GPU monitoring enabled")
except ImportError:
    print("⚠️  Install GPUtil and psutil for GPU monitoring: pip install GPUtil psutil")
    print("   GPU monitoring will be disabled but system will still work")
    GPU_MONITORING = False

# 🔧 CUSTOM SERVER MANAGEMENT
from server_manager import SGLangServerManager

# 💡 LEARNING: Optional Dependencies
# GPUtil and psutil are optional but provide valuable insights:
# - GPUtil: Real-time GPU utilization, memory usage, temperature
# - psutil: CPU, memory, and process monitoring
# - System works without them, but monitoring is limited


# ================================================================================================
# STRUCTURED OUTPUT MODELS (LEARNING: Type-Safe Data Validation)
# ================================================================================================

class ClassificationResult(BaseModel):
    """
    🎓 LEARNING: Pydantic Model for Structured Classification Output
    
    This demonstrates production-ready structured output patterns:
    1. TYPE SAFETY: Automatic validation of response structure
    2. DOCUMENTATION: Self-documenting with field descriptions
    3. SERIALIZATION: Easy conversion to/from JSON
    4. IDE SUPPORT: Full autocomplete and type checking
    
    💡 WHY STRUCTURED OUTPUTS?
    - Prevent parsing errors from malformed responses
    - Provide clear contracts for API responses
    - Enable easy integration with downstream systems
    - Support automated testing and validation
    """
    
    # 🏷️ CORE CLASSIFICATION FIELDS
    predicted_class: str = Field(
        description="Primary predicted class/category",
        example="cat"
    )
    confidence: float = Field(
        description="Confidence score 0.0-1.0", 
        ge=0.0, le=1.0,  # Validation: must be between 0 and 1
        example=0.95
    )
    
    # 📊 DETAILED PREDICTIONS
    top_3_classes: List[Dict[str, float]] = Field(
        description="Top 3 predictions with scores",
        example=[{"cat": 0.95}, {"dog": 0.03}, {"bird": 0.02}]
    )
    
    # 📝 DESCRIPTIVE FIELDS
    description: str = Field(
        description="Detailed description of the image",
        example="A orange tabby cat sitting on a wooden table"
    )
    reasoning: str = Field(
        description="Explanation for the classification",
        example="The image shows clear feline features including pointed ears, whiskers, and typical cat posture"
    )
    
    # 🔧 EXTENSIBLE METADATA
    metadata: Dict[str, Any] = Field(
        description="Additional metadata",
        default_factory=dict,
        example={"image_size": "1024x768", "processing_time": 2.3}
    )


class BatchClassificationResult(BaseModel):
    """Results for batch classification."""
    total_images: int = Field(description="Total number of images processed")
    successful_classifications: int = Field(description="Number of successful classifications")
    failed_classifications: int = Field(description="Number of failed classifications")
    processing_time: float = Field(description="Total processing time in seconds")
    average_time_per_image: float = Field(description="Average time per image")
    results: List[Dict[str, Any]] = Field(description="Individual results")
    performance_metrics: Dict[str, float] = Field(description="Performance metrics")


@dataclass
class ClassificationConfig:
    """
    🎓 LEARNING: Configuration Management with Dataclasses
    
    This demonstrates clean configuration patterns:
    1. CENTRALIZED SETTINGS: All configuration in one place
    2. TYPE HINTS: Clear parameter types for IDE support
    3. DEFAULTS: Sensible defaults for quick setup
    4. DOCUMENTATION: Inline comments explaining each setting
    
    💡 CONFIGURATION CATEGORIES:
    - Model & Network: What model and where to run it
    - Parallelism: How to distribute work across resources
    - Performance: Memory and processing tuning
    - Task-specific: Classification-specific settings
    """
    
    # 🏗️ MODEL & NETWORK CONFIGURATION
    model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct"  # Model to load
    host: str = "0.0.0.0"                             # Server host (all interfaces)
    port: int = 30000                                 # Server port
    
    # ⚡ PARALLELISM SETTINGS (KEY LEARNING AREA)
    tp_size: int = 2                    # 🔧 Tensor Parallelism: number of GPUs for model
    max_data_workers: int = 4           # 🔧 Data Parallelism: concurrent image processors  
    max_concurrent_requests: int = 8    # 🔧 API Concurrency: max simultaneous requests
    
    # 💾 MEMORY & PERFORMANCE TUNING
    mem_fraction: float = 0.85          # GPU memory fraction (85% = aggressive but safe)
    max_running_requests: int = 100     # Server-side request queue limit
    
    # 🎯 CLASSIFICATION-SPECIFIC SETTINGS
    temperature: float = 0.1            # Low temperature for consistent classification
    max_tokens: int = 1024             # Sufficient for classification + reasoning
    
    # 🏷️ TASK CUSTOMIZATION
    custom_categories: Optional[List[str]] = None  # Override default categories
    
    # 💡 LEARNING NOTES:
    # - tp_size=2: Distributes model across 2 GPUs (tensor parallel)
    # - max_data_workers=4: Process 4 images simultaneously (data parallel)  
    # - max_concurrent_requests=8: Balance between throughput and resource usage
    # - temperature=0.1: Low randomness for consistent classification results


class GPUMonitor:
    """
    🎓 LEARNING: Real-time GPU Performance Monitoring
    
    This class demonstrates production monitoring patterns:
    1. BACKGROUND MONITORING: Non-blocking performance tracking
    2. THREAD SAFETY: Safe concurrent data collection
    3. METRIC AGGREGATION: Collecting multiple performance metrics
    4. RESOURCE MANAGEMENT: Proper thread lifecycle management
    
    🔍 WHY GPU MONITORING?
    - Understand resource utilization during parallel processing
    - Detect performance bottlenecks and optimization opportunities
    - Monitor for thermal throttling or memory issues
    - Validate that tensor parallelism is working effectively
    
    📊 METRICS COLLECTED:
    - GPU Utilization: How busy each GPU is (0-100%)
    - Memory Usage: How much VRAM is being used
    - Temperature: GPU thermal status
    - Timestamps: When each measurement was taken
    """
    
    def __init__(self):
        # 🔧 MONITORING CAPABILITY
        self.monitoring = GPU_MONITORING
        
        # 📊 PERFORMANCE DATA STORAGE
        # Each list contains time-series data for analysis
        self.stats = {
            "gpu_utilization": [],  # List of [gpu0_util, gpu1_util, ...] for each timestamp
            "memory_usage": [],     # List of [gpu0_mem%, gpu1_mem%, ...] for each timestamp  
            "temperatures": [],     # List of [gpu0_temp, gpu1_temp, ...] for each timestamp
            "timestamps": []        # When each measurement was taken
        }
        
        # 🔄 THREAD MANAGEMENT
        self.monitoring_active = False  # Flag to control monitoring thread
        self.monitor_thread = None      # Thread handle for cleanup
        
        # 💡 LEARNING: Thread-based Background Monitoring
        # We use a separate thread so monitoring doesn't block main processing
    
    def start_monitoring(self, interval: float = 1.0):
        """Start GPU monitoring in background thread."""
        if not self.monitoring:
            return
        
        self.monitoring_active = True
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(interval,),
            daemon=True
        )
        self.monitor_thread.start()
        print(f"🔍 GPU monitoring started (interval: {interval}s)")
    
    def stop_monitoring(self):
        """Stop GPU monitoring."""
        self.monitoring_active = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2)
        print("🛑 GPU monitoring stopped")
    
    def _monitor_loop(self, interval: float):
        """Background monitoring loop."""
        while self.monitoring_active:
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    self.stats["gpu_utilization"].append([gpu.load * 100 for gpu in gpus])
                    self.stats["memory_usage"].append([gpu.memoryUtil * 100 for gpu in gpus])
                    self.stats["temperatures"].append([gpu.temperature for gpu in gpus])
                    self.stats["timestamps"].append(time.time())
                
                time.sleep(interval)
            except Exception as e:
                print(f"⚠️  GPU monitoring error: {e}")
                break
    
    def get_current_stats(self) -> Dict[str, Any]:
        """Get current GPU statistics."""
        if not self.monitoring:
            return {"error": "GPU monitoring not available"}
        
        try:
            gpus = GPUtil.getGPUs()
            if not gpus:
                return {"error": "No GPUs found"}
            
            return {
                "gpu_count": len(gpus),
                "utilization": [f"{gpu.load * 100:.1f}%" for gpu in gpus],
                "memory_used": [f"{gpu.memoryUsed}MB" for gpu in gpus],
                "memory_total": [f"{gpu.memoryTotal}MB" for gpu in gpus],
                "memory_util": [f"{gpu.memoryUtil * 100:.1f}%" for gpu in gpus],
                "temperature": [f"{gpu.temperature}°C" for gpu in gpus],
                "names": [gpu.name for gpu in gpus]
            }
        except Exception as e:
            return {"error": f"Failed to get GPU stats: {e}"}
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics from monitoring session."""
        if not self.stats["timestamps"]:
            return {"error": "No monitoring data available"}
        
        try:
            gpu_count = len(self.stats["gpu_utilization"][0]) if self.stats["gpu_utilization"] else 0
            
            summary = {
                "monitoring_duration": self.stats["timestamps"][-1] - self.stats["timestamps"][0],
                "data_points": len(self.stats["timestamps"]),
                "gpu_count": gpu_count
            }
            
            if gpu_count > 0:
                # Average utilization per GPU
                avg_util = np.mean(self.stats["gpu_utilization"], axis=0)
                max_util = np.max(self.stats["gpu_utilization"], axis=0)
                
                summary.update({
                    "avg_gpu_utilization": [f"{util:.1f}%" for util in avg_util],
                    "max_gpu_utilization": [f"{util:.1f}%" for util in max_util],
                    "avg_memory_usage": [f"{mem:.1f}%" for mem in np.mean(self.stats["memory_usage"], axis=0)],
                    "max_temperature": [f"{temp:.1f}°C" for temp in np.max(self.stats["temperatures"], axis=0)]
                })
            
            return summary
        except Exception as e:
            return {"error": f"Failed to compute summary: {e}"}


class ImageClassificationSystem:
    """
    Advanced image classification system with parallel processing.
    
    This system provides:
    - Tensor parallelism across multiple GPUs
    - Data parallelism for batch processing
    - Structured classification outputs
    - Performance monitoring
    - Multiple classification strategies
    """
    
    def __init__(self, config: ClassificationConfig):
        """
        Initialize the classification system.
        
        Args:
            config: ClassificationConfig with all settings
        """
        self.config = config
        self.server_manager = None
        self.client = None
        self.gpu_monitor = GPUMonitor()
        
        # Performance tracking
        self.performance_stats = {
            "total_images_processed": 0,
            "total_processing_time": 0.0,
            "successful_classifications": 0,
            "failed_classifications": 0,
            "gpu_stats": []
        }
    
    def initialize_system(self) -> bool:
        """
        Initialize the classification system with tensor parallelism.
        
        Returns:
            bool: True if initialization successful
        """
        print(f"🚀 Initializing Image Classification System")
        print(f"   Model: {self.config.model_path}")
        print(f"   Tensor Parallelism: {self.config.tp_size} GPUs")
        print(f"   Data Workers: {self.config.max_data_workers}")
        print(f"   Max Concurrent Requests: {self.config.max_concurrent_requests}")
        
        # Initialize server manager with tensor parallelism
        self.server_manager = SGLangServerManager(
            model_path=self.config.model_path,
            host=self.config.host,
            port=self.config.port,
            mem_fraction=self.config.mem_fraction,
            enable_multimodal=True,
            tp_size=self.config.tp_size,  # Enable tensor parallelism
            max_running_requests=self.config.max_running_requests,
            custom_args={
                "disable-cuda-graph": True,  # Often needed for multi-GPU
                "max-model-len": 4096,
                "gpu-memory-utilization": self.config.mem_fraction
            }
        )
        
        # Start server
        if not self.server_manager.start_server(timeout=600):  # Longer timeout for multi-GPU
            print("❌ Failed to start server with tensor parallelism")
            return False
        
        # Initialize client
        if not self.server_manager.is_server_running():
            print("❌ Server not responsive")
            return False
        
        self.client = OpenAI(
            base_url=self.server_manager.base_url,
            api_key="EMPTY"
        )
        
        # Start GPU monitoring
        self.gpu_monitor.start_monitoring()
        
        print("✅ Classification system initialized successfully")
        return True
    
    def create_classification_prompt(self, custom_categories: Optional[List[str]] = None) -> str:
        """
        Create a detailed classification prompt.
        
        Args:
            custom_categories: Optional list of specific categories to classify into
            
        Returns:
            str: Formatted classification prompt
        """
        base_prompt = """
Analyze this image and provide a detailed classification. Your response must be in valid JSON format with the following structure:

{
    "predicted_class": "main category or class name",
    "confidence": 0.95,
    "top_3_classes": [
        {"class": "primary_class", "confidence": 0.95},
        {"class": "secondary_class", "confidence": 0.85},
        {"class": "tertiary_class", "confidence": 0.75}
    ],
    "description": "detailed description of what you see in the image",
    "reasoning": "explanation of why you classified it this way",
    "metadata": {
        "image_type": "photograph/drawing/screenshot/etc",
        "scene_setting": "indoor/outdoor/studio/etc",
        "primary_objects": ["list", "of", "main", "objects"],
        "colors": ["dominant", "colors"],
        "style": "realistic/artistic/cartoon/etc"
    }
}
"""
        
        if custom_categories:
            categories_text = "\n".join([f"- {cat}" for cat in custom_categories])
            base_prompt += f"""
IMPORTANT: Classify into one of these specific categories:
{categories_text}

The predicted_class must be exactly one of the categories listed above.
"""
        
        base_prompt += "\n\nRespond ONLY with valid JSON. No additional text or formatting."
        return base_prompt
    
    def encode_image_to_base64(self, image_path: str) -> Optional[str]:
        """Encode image to base64 for API transmission."""
        try:
            with open(image_path, "rb") as image_file:
                import base64
                encoded = base64.b64encode(image_file.read()).decode('utf-8')
                return encoded
        except Exception as e:
            print(f"❌ Error encoding image {image_path}: {e}")
            return None
    
    def classify_single_image(self, 
                            image_path: str,
                            custom_categories: Optional[List[str]] = None) -> Optional[ClassificationResult]:
        """
        Classify a single image.
        
        Args:
            image_path: Path to the image file
            custom_categories: Optional specific categories
            
        Returns:
            ClassificationResult or None if failed
        """
        if not self.client:
            print("❌ Client not initialized")
            return None
        
        try:
            # Encode image
            base64_image = self.encode_image_to_base64(image_path)
            if not base64_image:
                return None
            
            # Determine MIME type
            ext = os.path.splitext(image_path)[1].lower()
            mime_type = {
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg', 
                '.png': 'image/png',
                '.gif': 'image/gif',
                '.webp': 'image/webp'
            }.get(ext, 'image/jpeg')
            
            # Create message
            prompt = self.create_classification_prompt(custom_categories)
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_image}",
                            "detail": "high"
                        }
                    }
                ]
            }]
            
            start_time = time.time()
            
            # Make API request
            response = self.client.chat.completions.create(
                model=self.config.model_path,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens
            )
            
            processing_time = time.time() - start_time
            result_text = response.choices[0].message.content
            
            # Parse JSON response
            try:
                # Clean response
                json_text = result_text.strip()
                if json_text.startswith("```json"):
                    json_text = json_text[7:]
                if json_text.endswith("```"):
                    json_text = json_text[:-3]
                json_text = json_text.strip()
                
                # Parse and validate
                json_data = json.loads(json_text)
                classification_result = ClassificationResult(**json_data)
                
                # Update stats
                self.performance_stats["successful_classifications"] += 1
                self.performance_stats["total_processing_time"] += processing_time
                
                return classification_result
                
            except json.JSONDecodeError as e:
                print(f"❌ JSON parsing error for {image_path}: {e}")
                print(f"Raw response: {result_text[:200]}...")
                self.performance_stats["failed_classifications"] += 1
                return None
            except Exception as e:
                print(f"❌ Validation error for {image_path}: {e}")
                self.performance_stats["failed_classifications"] += 1
                return None
                
        except Exception as e:
            print(f"❌ Classification error for {image_path}: {e}")
            self.performance_stats["failed_classifications"] += 1
            return None
    
    def classify_batch_data_parallel(self, 
                                   image_paths: List[str],
                                   custom_categories: Optional[List[str]] = None,
                                   progress_callback: Optional[callable] = None) -> BatchClassificationResult:
        """
        Classify multiple images using data parallelism.
        
        Args:
            image_paths: List of image paths
            custom_categories: Optional specific categories
            progress_callback: Optional callback for progress updates
            
        Returns:
            BatchClassificationResult with all results
        """
        print(f"🔄 Starting batch classification of {len(image_paths)} images")
        print(f"   Data Workers: {self.config.max_data_workers}")
        print(f"   Max Concurrent: {self.config.max_concurrent_requests}")
        
        start_time = time.time()
        results = []
        
        def classify_with_progress(image_path: str) -> Dict[str, Any]:
            """Classify single image with progress tracking."""
            try:
                img_start = time.time()
                classification = self.classify_single_image(image_path, custom_categories)
                img_time = time.time() - img_start
                
                result = {
                    "image_path": image_path,
                    "success": classification is not None,
                    "processing_time": img_time,
                    "result": classification.model_dump() if classification else None,
                    "error": None
                }
                
                if progress_callback:
                    progress_callback(result)
                
                return result
                
            except Exception as e:
                result = {
                    "image_path": image_path,
                    "success": False,
                    "processing_time": 0,
                    "result": None,
                    "error": str(e)
                }
                
                if progress_callback:
                    progress_callback(result)
                
                return result
        
        # Use ThreadPoolExecutor for I/O bound operations (API calls)
        with ThreadPoolExecutor(max_workers=self.config.max_data_workers) as executor:
            # Submit all tasks
            future_to_path = {
                executor.submit(classify_with_progress, path): path 
                for path in image_paths
            }
            
            completed = 0
            for future in as_completed(future_to_path):
                path = future_to_path[future]
                try:
                    result = future.result()
                    results.append(result)
                    completed += 1
                    
                    # Progress update
                    success_icon = "✅" if result["success"] else "❌"
                    print(f"{success_icon} [{completed}/{len(image_paths)}] {os.path.basename(path)}: {result['processing_time']:.2f}s")
                    
                except Exception as e:
                    print(f"❌ [{completed}/{len(image_paths)}] {os.path.basename(path)}: {e}")
                    results.append({
                        "image_path": path,
                        "success": False,
                        "processing_time": 0,
                        "result": None,
                        "error": str(e)
                    })
                    completed += 1
        
        # Calculate summary statistics
        total_time = time.time() - start_time
        successful = sum(1 for r in results if r["success"])
        failed = len(results) - successful
        avg_time = total_time / len(results) if results else 0
        
        # Get GPU performance metrics
        gpu_stats = self.gpu_monitor.get_current_stats()
        
        # Update global stats
        self.performance_stats["total_images_processed"] += len(image_paths)
        
        # Create batch result
        batch_result = BatchClassificationResult(
            total_images=len(image_paths),
            successful_classifications=successful,
            failed_classifications=failed,
            processing_time=total_time,
            average_time_per_image=avg_time,
            results=results,
            performance_metrics={
                "images_per_second": len(image_paths) / total_time if total_time > 0 else 0,
                "success_rate": successful / len(image_paths) if image_paths else 0,
                "total_tokens": sum(r.get("tokens", 0) for r in results if r["success"]),
                "gpu_utilization": gpu_stats
            }
        )
        
        print(f"\n📊 Batch Classification Summary:")
        print(f"   Total Images: {len(image_paths)}")
        print(f"   Successful: {successful}")
        print(f"   Failed: {failed}")
        print(f"   Total Time: {total_time:.2f}s")
        print(f"   Avg Time/Image: {avg_time:.2f}s")
        print(f"   Images/Second: {len(image_paths) / total_time:.2f}")
        print(f"   Success Rate: {successful/len(image_paths)*100:.1f}%")
        
        return batch_result
    
    def classify_dataset_directory(self, 
                                 dataset_dir: str,
                                 custom_categories: Optional[List[str]] = None,
                                 file_extensions: List[str] = None) -> BatchClassificationResult:
        """
        Classify all images in a directory.
        
        Args:
            dataset_dir: Directory containing images
            custom_categories: Optional specific categories
            file_extensions: List of allowed file extensions
            
        Returns:
            BatchClassificationResult
        """
        if file_extensions is None:
            file_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp']
        
        # Find all image files
        image_paths = []
        dataset_path = Path(dataset_dir)
        
        if not dataset_path.exists():
            print(f"❌ Dataset directory not found: {dataset_dir}")
            return BatchClassificationResult(
                total_images=0, successful_classifications=0, failed_classifications=0,
                processing_time=0, average_time_per_image=0, results=[],
                performance_metrics={}
            )
        
        for ext in file_extensions:
            image_paths.extend(list(dataset_path.glob(f"**/*{ext}")))
            image_paths.extend(list(dataset_path.glob(f"**/*{ext.upper()}")))
        
        image_paths = [str(p) for p in image_paths]
        
        print(f"📁 Found {len(image_paths)} images in {dataset_dir}")
        
        if not image_paths:
            print("⚠️  No images found in directory")
            return BatchClassificationResult(
                total_images=0, successful_classifications=0, failed_classifications=0,
                processing_time=0, average_time_per_image=0, results=[],
                performance_metrics={}
            )
        
        # Progress callback
        def progress_callback(result):
            if result["success"]:
                pred_class = result["result"]["predicted_class"]
                confidence = result["result"]["confidence"]
                print(f"   → {pred_class} ({confidence:.2f})")
        
        return self.classify_batch_data_parallel(image_paths, custom_categories, progress_callback)
    
    def export_results(self, 
                      batch_result: BatchClassificationResult,
                      output_file: str,
                      format: str = "json") -> bool:
        """
        Export classification results to file.
        
        Args:
            batch_result: Batch classification results
            output_file: Output file path
            format: Export format ("json", "csv")
            
        Returns:
            bool: True if export successful
        """
        try:
            if format.lower() == "json":
                with open(output_file, 'w') as f:
                    json.dump(batch_result.model_dump(), f, indent=2)
                    
            elif format.lower() == "csv":
                import pandas as pd
                
                # Flatten results for CSV
                rows = []
                for result in batch_result.results:
                    if result["success"] and result["result"]:
                        row = {
                            "image_path": result["image_path"],
                            "predicted_class": result["result"]["predicted_class"],
                            "confidence": result["result"]["confidence"],
                            "processing_time": result["processing_time"],
                            "description": result["result"]["description"]
                        }
                        
                        # Add top 3 predictions
                        for i, pred in enumerate(result["result"]["top_3_classes"][:3]):
                            row[f"top_{i+1}_class"] = pred["class"]
                            row[f"top_{i+1}_confidence"] = pred["confidence"]
                        
                        rows.append(row)
                
                df = pd.DataFrame(rows)
                df.to_csv(output_file, index=False)
            
            print(f"📄 Results exported to: {output_file}")
            return True
            
        except Exception as e:
            print(f"❌ Export failed: {e}")
            return False
    
    def get_system_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive system performance summary."""
        gpu_summary = self.gpu_monitor.get_summary_stats()
        
        return {
            "classification_stats": self.performance_stats,
            "gpu_performance": gpu_summary,
            "system_info": {
                "tensor_parallelism": self.config.tp_size,
                "data_workers": self.config.max_data_workers,
                "max_concurrent": self.config.max_concurrent_requests,
                "memory_fraction": self.config.mem_fraction
            }
        }
    
    def shutdown(self):
        """Shutdown the classification system."""
        print("🛑 Shutting down classification system...")
        
        # Stop GPU monitoring
        self.gpu_monitor.stop_monitoring()
        
        # Stop server
        if self.server_manager:
            self.server_manager.stop_server()
        
        print("✅ Classification system shutdown complete")


def create_sample_dataset(dataset_dir: str = "sample_dataset", num_images: int = 10):
    """Create a sample dataset for testing classification."""
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Sample image URLs for different categories
    sample_images = {
        "animals": [
            "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/300px-Cat03.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7a/Humpback_Whale_underwater_shot.jpg/300px-Humpback_Whale_underwater_shot.jpg",
        ],
        "vehicles": [
            "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9a/Red_Ford_Model_A_1930.jpg/300px-Red_Ford_Model_A_1930.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e8/Boeing_777-300ER_Singapore_Airlines.jpg/300px-Boeing_777-300ER_Singapore_Airlines.jpg",
        ],
        "nature": [
            "https://upload.wikimedia.org/wikipedia/commons/thumb/5/50/Vd-Ld-SunFlowers.jpg/300px-Vd-Ld-SunFlowers.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e1/FullMoon2010.jpg/300px-FullMoon2010.jpg",
        ],
        "buildings": [
            "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/New_york_times_square-terabass.jpg/300px-New_york_times_square-terabass.jpg",
        ]
    }
    
    downloaded = 0
    for category, urls in sample_images.items():
        category_dir = os.path.join(dataset_dir, category)
        os.makedirs(category_dir, exist_ok=True)
        
        for i, url in enumerate(urls):
            if downloaded >= num_images:
                break
                
            try:
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                
                filename = f"{category}_{i+1}.jpg"
                filepath = os.path.join(category_dir, filename)
                
                with open(filepath, "wb") as f:
                    f.write(response.content)
                
                print(f"📥 Downloaded: {filepath}")
                downloaded += 1
                
            except Exception as e:
                print(f"❌ Failed to download {url}: {e}")
        
        if downloaded >= num_images:
            break
    
    print(f"✅ Sample dataset created with {downloaded} images in {dataset_dir}")


def main():
    """
    Main function demonstrating image classification with parallelism.
    """
    print("🎯 Image Classification with GPU Tensor & Data Parallelism")
    print("=" * 60)
    
    # Configuration
    config = ClassificationConfig(
        model_path="Qwen/Qwen2.5-VL-7B-Instruct",
        tp_size=2,  # Use 2 GPUs for tensor parallelism
        max_data_workers=4,  # 4 parallel workers for data processing
        max_concurrent_requests=8,
        mem_fraction=0.85,
        custom_categories=[
            "animals", "vehicles", "nature", "buildings", 
            "people", "food", "technology", "art", "sports", "other"
        ]
    )
    
    # Initialize classification system
    classification_system = ImageClassificationSystem(config)
    
    try:
        # Initialize system with tensor parallelism
        if not classification_system.initialize_system():
            print("❌ Failed to initialize classification system")
            return
        
        # Create sample dataset if needed
        dataset_dir = "sample_dataset"
        if not os.path.exists(dataset_dir):
            print("\n📁 Creating sample dataset...")
            create_sample_dataset(dataset_dir, num_images=12)
        
        # Example 1: Single image classification
        print("\n" + "="*50)
        print("🖼️  Example 1: Single Image Classification")
        
        sample_images = list(Path(dataset_dir).glob("**/*.jpg"))[:3]
        for img_path in sample_images:
            print(f"\n🔍 Classifying: {img_path}")
            result = classification_system.classify_single_image(
                str(img_path), 
                config.custom_categories
            )
            if result:
                print(f"   Class: {result.predicted_class}")
                print(f"   Confidence: {result.confidence:.2f}")
                print(f"   Description: {result.description[:100]}...")
        
        # Example 2: Batch classification with data parallelism
        print("\n" + "="*50)
        print("🔄 Example 2: Batch Classification (Data Parallel)")
        
        batch_result = classification_system.classify_dataset_directory(
            dataset_dir,
            config.custom_categories
        )
        
        # Example 3: Performance analysis
        print("\n" + "="*50)
        print("📊 Example 3: Performance Analysis")
        
        performance = classification_system.get_system_performance_summary()
        print(f"GPU Performance Summary:")
        gpu_perf = performance["gpu_performance"]
        if "error" not in gpu_perf:
            print(f"   GPUs Used: {gpu_perf.get('gpu_count', 'Unknown')}")
            print(f"   Monitoring Duration: {gpu_perf.get('monitoring_duration', 0):.1f}s")
            if "avg_gpu_utilization" in gpu_perf:
                for i, util in enumerate(gpu_perf["avg_gpu_utilization"]):
                    print(f"   GPU {i} Avg Utilization: {util}")
        
        print(f"\nClassification Performance:")
        stats = performance["classification_stats"]
        print(f"   Total Images: {stats['total_images_processed']}")
        print(f"   Successful: {stats['successful_classifications']}")
        print(f"   Failed: {stats['failed_classifications']}")
        print(f"   Total Time: {stats['total_processing_time']:.2f}s")
        
        # Example 4: Export results
        print("\n" + "="*50)
        print("📄 Example 4: Export Results")
        
        classification_system.export_results(
            batch_result,
            "classification_results.json",
            "json"
        )
        
        try:
            classification_system.export_results(
                batch_result,
                "classification_results.csv",
                "csv"
            )
        except ImportError:
            print("⚠️  Install pandas for CSV export: pip install pandas")
        
        # Example 5: Category distribution analysis
        print("\n" + "="*50)
        print("📈 Example 5: Classification Distribution")
        
        successful_results = [r for r in batch_result.results if r["success"]]
        if successful_results:
            class_counts = {}
            for result in successful_results:
                pred_class = result["result"]["predicted_class"]
                class_counts[pred_class] = class_counts.get(pred_class, 0) + 1
            
            print("Category Distribution:")
            for category, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
                percentage = count / len(successful_results) * 100
                print(f"   {category}: {count} images ({percentage:.1f}%)")
        
        print("\n" + "="*50)
        print("✅ Image classification examples completed!")
        print("💡 Check the exported results files for detailed analysis")
        
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Ensure clean shutdown
        classification_system.shutdown()


if __name__ == "__main__":
    main()