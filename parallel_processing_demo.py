#!/usr/bin/env python3
"""
Parallel Processing Demo - Educational Guide
============================================

🎓 EDUCATIONAL OBJECTIVES:
This script provides a clear, step-by-step introduction to parallel processing concepts:
1. UNDERSTAND the difference between sequential and parallel processing
2. OBSERVE tensor parallelism (model distribution across GPUs)
3. MEASURE data parallelism (concurrent image processing)
4. COMPARE performance gains and efficiency
5. LEARN when and why to use each approach

🔍 CORE CONCEPTS EXPLAINED:

📚 SEQUENTIAL PROCESSING:
┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
│ Image 1 │ -> │ Image 2 │ -> │ Image 3 │ -> │ Image 4 │
└─────────┘    └─────────┘    └─────────┘    └─────────┘
Total Time = Time1 + Time2 + Time3 + Time4

⚡ PARALLEL PROCESSING (Data Parallelism):
┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
│ Image 1 │    │ Image 2 │    │ Image 3 │    │ Image 4 │
│Worker 1 │    │Worker 2 │    │Worker 3 │    │Worker 4 │
└─────────┘    └─────────┘    └─────────┘    └─────────┘
Total Time ≈ Max(Time1, Time2, Time3, Time4)

🖥️ TENSOR PARALLELISM (Under the Hood):
GPU 0: [Model Part A] ←→ GPU 1: [Model Part B]
Both GPUs work together on each inference

💡 KEY LEARNING POINTS:
- Sequential: Simple but slow for large datasets
- Data Parallel: Faster throughput, scales with workers
- Tensor Parallel: Enables larger models, reduces per-GPU memory
- Combined: Best performance for production workloads

🎯 WHEN TO USE:
- Sequential: Testing, debugging, small datasets
- Data Parallel: Large datasets, multiple independent tasks
- Tensor Parallel: Models too large for single GPU
- Combined: Production systems with high throughput needs
"""

# ================================================================================================
# IMPORTS FOR PARALLEL PROCESSING DEMONSTRATION
# ================================================================================================

import os        # File system operations
import time      # Performance timing and measurement
import json      # Data serialization (if needed)
from typing import List, Dict, Any  # Type hints for clarity
from pathlib import Path           # Modern path handling

# ⚡ PARALLEL PROCESSING
from concurrent.futures import ThreadPoolExecutor
# 📚 LEARNING: ThreadPoolExecutor
# - Manages a pool of worker threads
# - Distributes tasks across multiple threads
# - Handles thread creation, management, and cleanup
# - Perfect for I/O-bound tasks like API calls

# 🔧 SGLang INTEGRATION
from server_manager import SGLangServerManager  # Our custom server manager
from openai import OpenAI                      # API client

# 💡 LEARNING NOTE: Import Strategy
# We keep imports minimal and focused:
# - concurrent.futures: Core parallel processing
# - Custom modules: SGLang-specific functionality
# - Standard library: Basic operations


class SimpleParallelDemo:
    """
    🎓 LEARNING: Educational Parallel Processing Demonstration
    
    This class is designed for learning, not production use. It demonstrates:
    1. CLEAR SEPARATION: Sequential vs parallel processing methods
    2. PERFORMANCE MEASUREMENT: Timing and efficiency calculations
    3. VISUAL FEEDBACK: Progress indicators and result comparison
    4. EDUCATIONAL FOCUS: Simplified code with extensive comments
    
    🔍 CLASS DESIGN PRINCIPLES:
    - Simple and readable code over optimization
    - Clear method names that explain what they do
    - Comprehensive logging for learning insights
    - Side-by-side comparison of approaches
    
    💡 LEARNING APPROACH:
    Instead of complex production systems, this focuses on understanding:
    - How parallel processing works conceptually
    - What performance gains are possible
    - When parallel processing helps vs hurts
    - How to measure and interpret results
    """
    
    def __init__(self, 
                 model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                 tp_size: int = 2,
                 max_workers: int = 4):
        """
        🎓 LEARNING: Demo System Initialization
        
        Args:
            model_path: Path to the model
                       📚 Can be local path or HuggingFace model ID
            tp_size: Number of GPUs for tensor parallelism
                    📚 2 = split model across 2 GPUs, 1 = single GPU
            max_workers: Number of parallel workers for data processing
                        📚 4 = process 4 images simultaneously
        
        🔍 PARAMETER SELECTION GUIDE:
        - tp_size: Set to number of available GPUs (1-8 typically)
        - max_workers: Start with 2-4, increase if you have more CPU cores
        - Higher values aren't always better (diminishing returns)
        
        💡 LEARNING: Why These Specific Values?
        - tp_size=2: Good balance for learning (not too complex)
        - max_workers=4: Enough to show parallel benefits without overwhelming
        - These values work well for most educational scenarios
        """
        # 📝 LEARNING: Instance Variable Setup
        self.model_path = model_path      # Which model to use
        self.tp_size = tp_size           # GPU count for tensor parallelism
        self.max_workers = max_workers   # Worker count for data parallelism
        self.server_manager = None       # Will hold SGLang server manager
        self.client = None              # Will hold OpenAI client
        
        # 📊 EDUCATIONAL DISPLAY
        print(f"🚀 Parallel Processing Demo")
        print(f"   Model: {model_path}")
        print(f"   Tensor Parallelism: {tp_size} GPUs")
        print(f"   Data Workers: {max_workers}")
        
        # 💡 LEARNING EXPLANATION
        print(f"\n🎓 What This Means:")
        print(f"   • Model will be split across {tp_size} GPUs (if available)")
        print(f"   • Up to {max_workers} images can be processed simultaneously")
        print(f"   • Each image classification uses the full distributed model")
        print(f"   • We'll compare this against sequential (one-at-a-time) processing")
    
    def setup_server(self) -> bool:
        """
        🎓 LEARNING: SGLang Server Setup with Tensor Parallelism
        
        This method demonstrates how to configure SGLang for optimal parallel processing.
        """
        print("\n📡 Setting up server with tensor parallelism...")
        
        # 🔧 LEARNING: SGLang Server Configuration for Parallelism
        self.server_manager = SGLangServerManager(
            model_path=self.model_path,
            port=30000,
            enable_multimodal=True,        # Required for vision models
            
            # 🖥️ TENSOR PARALLELISM CONFIGURATION
            tp_size=self.tp_size,          # 📚 KEY: This splits model across GPUs
            
            # 💾 MEMORY MANAGEMENT
            mem_fraction=0.8,              # Use 80% of each GPU's memory
            max_running_requests=50,       # Limit concurrent requests
            
            # 🔧 MULTI-GPU OPTIMIZATIONS
            custom_args={
                "disable-cuda-graph": True,    # 📚 Often needed for multi-GPU stability
                # CUDA graphs can cause issues with tensor parallelism
            }
        )
        
        # 💡 LEARNING NOTES:
        # - tp_size=2: Model weights split across 2 GPUs
        # - Each GPU processes part of each forward pass
        # - GPUs communicate during inference (adds latency but enables larger models)
        # - disable-cuda-graph: Prevents optimization conflicts with multi-GPU
        
        if self.server_manager.start_server(timeout=300):
            self.client = OpenAI(
                base_url=self.server_manager.base_url,
                api_key="EMPTY"
            )
            print("✅ Server ready with tensor parallelism!")
            return True
        else:
            print("❌ Failed to start server")
            return False
    
    def classify_single_image(self, image_path: str) -> Dict[str, Any]:
        """
        Classify a single image (simplified version).
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dict with classification result
        """
        try:
            import base64
            
            # Encode image to base64
            with open(image_path, "rb") as f:
                encoded_image = base64.b64encode(f.read()).decode('utf-8')
            
            # Simple classification prompt
            prompt = """
Look at this image and classify it into one of these categories:
- animals
- vehicles  
- nature
- buildings
- people
- objects
- other

Respond with just the category name and a confidence score (0-1).
Format: "Category: [category], Confidence: [score]"
"""
            
            # Create vision message
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{encoded_image}",
                            "detail": "auto"
                        }
                    }
                ]
            }]
            
            start_time = time.time()
            
            # Make API call (this uses the tensor-parallel model under the hood)
            response = self.client.chat.completions.create(
                model=self.model_path,
                messages=messages,
                temperature=0.1,
                max_tokens=100
            )
            
            processing_time = time.time() - start_time
            result_text = response.choices[0].message.content
            
            return {
                "image_path": image_path,
                "result": result_text,
                "processing_time": processing_time,
                "success": True
            }
            
        except Exception as e:
            return {
                "image_path": image_path,
                "result": None,
                "processing_time": 0,
                "success": False,
                "error": str(e)
            }
    
    def sequential_processing(self, image_paths: List[str]) -> List[Dict[str, Any]]:
        """
        Process images one by one (sequential processing).
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            List of classification results
        """
        print(f"\n🔄 Sequential Processing ({len(image_paths)} images)")
        
        results = []
        start_time = time.time()
        
        for i, image_path in enumerate(image_paths, 1):
            print(f"   Processing {i}/{len(image_paths)}: {os.path.basename(image_path)}")
            result = self.classify_single_image(image_path)
            results.append(result)
            
            if result["success"]:
                print(f"      → {result['result'][:50]}... ({result['processing_time']:.2f}s)")
            else:
                print(f"      → Error: {result.get('error', 'Unknown')}")
        
        total_time = time.time() - start_time
        successful = sum(1 for r in results if r["success"])
        
        print(f"\n📊 Sequential Results:")
        print(f"   Total time: {total_time:.2f}s")
        print(f"   Avg time per image: {total_time/len(image_paths):.2f}s")
        print(f"   Successful: {successful}/{len(image_paths)}")
        
        return results
    
    def parallel_processing(self, image_paths: List[str]) -> List[Dict[str, Any]]:
        """
        Process images in parallel (data parallelism).
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            List of classification results
        """
        print(f"\n⚡ Parallel Processing ({len(image_paths)} images, {self.max_workers} workers)")
        
        start_time = time.time()
        results = []
        
        # Use ThreadPoolExecutor for parallel processing
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks at once
            future_to_path = {
                executor.submit(self.classify_single_image, path): path 
                for path in image_paths
            }
            
            # Collect results as they complete
            completed = 0
            for future in future_to_path:
                path = future_to_path[future]
                try:
                    result = future.result()
                    results.append(result)
                    completed += 1
                    
                    status = "✅" if result["success"] else "❌"
                    print(f"   {status} [{completed}/{len(image_paths)}] {os.path.basename(path)}: {result['processing_time']:.2f}s")
                    
                    if result["success"]:
                        print(f"      → {result['result'][:50]}...")
                    
                except Exception as e:
                    print(f"   ❌ [{completed}/{len(image_paths)}] {os.path.basename(path)}: {e}")
                    results.append({
                        "image_path": path,
                        "result": None,
                        "processing_time": 0,
                        "success": False,
                        "error": str(e)
                    })
                    completed += 1
        
        total_time = time.time() - start_time
        successful = sum(1 for r in results if r["success"])
        
        print(f"\n📊 Parallel Results:")
        print(f"   Total time: {total_time:.2f}s")
        print(f"   Avg time per image: {total_time/len(image_paths):.2f}s")
        print(f"   Successful: {successful}/{len(image_paths)}")
        print(f"   Speedup vs sequential: {len(image_paths)/self.max_workers:.1f}x theoretical")
        
        return results
    
    def compare_performance(self, image_paths: List[str]):
        """
        Compare sequential vs parallel processing performance.
        
        Args:
            image_paths: List of image file paths
        """
        print(f"\n🏁 Performance Comparison")
        print("=" * 40)
        
        # Sequential processing
        seq_start = time.time()
        seq_results = self.sequential_processing(image_paths)
        seq_time = time.time() - seq_start
        
        # Small delay between tests
        time.sleep(2)
        
        # Parallel processing  
        par_start = time.time()
        par_results = self.parallel_processing(image_paths)
        par_time = time.time() - par_start
        
        # Analysis
        seq_successful = sum(1 for r in seq_results if r["success"])
        par_successful = sum(1 for r in par_results if r["success"])
        
        speedup = seq_time / par_time if par_time > 0 else 0
        efficiency = speedup / self.max_workers * 100
        
        print(f"\n📈 Performance Analysis:")
        print(f"   Sequential Processing:")
        print(f"      Time: {seq_time:.2f}s")
        print(f"      Success rate: {seq_successful}/{len(image_paths)} ({seq_successful/len(image_paths)*100:.1f}%)")
        print(f"      Avg per image: {seq_time/len(image_paths):.2f}s")
        
        print(f"\n   Parallel Processing ({self.max_workers} workers):")
        print(f"      Time: {par_time:.2f}s")
        print(f"      Success rate: {par_successful}/{len(image_paths)} ({par_successful/len(image_paths)*100:.1f}%)")
        print(f"      Avg per image: {par_time/len(image_paths):.2f}s")
        
        print(f"\n   Performance Gain:")
        print(f"      Speedup: {speedup:.2f}x")
        print(f"      Efficiency: {efficiency:.1f}%")
        print(f"      Time saved: {seq_time - par_time:.2f}s ({(seq_time-par_time)/seq_time*100:.1f}%)")
        
        # GPU Utilization note
        print(f"\n   GPU Utilization:")
        print(f"      Tensor Parallelism: Model distributed across {self.tp_size} GPUs")
        print(f"      Data Parallelism: {self.max_workers} concurrent requests")
        print(f"      Combined Effect: Better GPU utilization + faster processing")
    
    def shutdown(self):
        """Shutdown the demo system."""
        if self.server_manager:
            self.server_manager.stop_server()
        print("✅ Demo system shutdown complete")


def download_test_images(num_images: int = 8) -> List[str]:
    """Download test images for the demo."""
    import requests
    
    test_images = [
        ("cat.jpg", "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/300px-Cat03.jpg"),
        ("car.jpg", "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9a/Red_Ford_Model_A_1930.jpg/300px-Red_Ford_Model_A_1930.jpg"),
        ("flower.jpg", "https://upload.wikimedia.org/wikipedia/commons/thumb/5/50/Vd-Ld-SunFlowers.jpg/300px-Vd-Ld-SunFlowers.jpg"),
        ("building.jpg", "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/New_york_times_square-terabass.jpg/300px-New_york_times_square-terabass.jpg"),
        ("whale.jpg", "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7a/Humpback_Whale_underwater_shot.jpg/300px-Humpback_Whale_underwater_shot.jpg"),
        ("plane.jpg", "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e8/Boeing_777-300ER_Singapore_Airlines.jpg/300px-Boeing_777-300ER_Singapore_Airlines.jpg"),
        ("moon.jpg", "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e1/FullMoon2010.jpg/300px-FullMoon2010.jpg"),
        ("food.jpg", "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6d/Good_Food_Display_-_NCI_Visuals_Online.jpg/300px-Good_Food_Display_-_NCI_Visuals_Online.jpg"),
    ]
    
    os.makedirs("demo_images", exist_ok=True)
    downloaded_paths = []
    
    for i, (filename, url) in enumerate(test_images[:num_images]):
        filepath = os.path.join("demo_images", filename)
        
        if os.path.exists(filepath):
            downloaded_paths.append(filepath)
            continue
        
        try:
            print(f"📥 Downloading {filename}...")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            with open(filepath, "wb") as f:
                f.write(response.content)
            
            downloaded_paths.append(filepath)
            print(f"   ✅ Downloaded: {filepath}")
            
        except Exception as e:
            print(f"   ❌ Failed to download {filename}: {e}")
    
    print(f"\n📁 Downloaded {len(downloaded_paths)} test images")
    return downloaded_paths


def main():
    """
    Main demo function.
    """
    print("🚀 GPU Tensor & Data Parallelism Demo")
    print("=" * 50)
    print("\nThis demo shows:")
    print("1. 🖥️  Tensor Parallelism: Model distributed across multiple GPUs")
    print("2. ⚡ Data Parallelism: Multiple images processed simultaneously")
    print("3. 📊 Performance comparison: Sequential vs Parallel processing")
    
    # Configuration
    demo = SimpleParallelDemo(
        model_path="Qwen/Qwen2.5-VL-7B-Instruct",
        tp_size=2,  # Use 2 GPUs for tensor parallelism
        max_workers=4  # 4 parallel workers for data processing
    )
    
    try:
        # Setup server with tensor parallelism
        if not demo.setup_server():
            print("❌ Failed to setup server. Check your GPU configuration.")
            return
        
        # Download test images
        print(f"\n📥 Setting up test images...")
        image_paths = download_test_images(num_images=8)
        
        if not image_paths:
            print("❌ No test images available")
            return
        
        print(f"\n🎯 Ready to demonstrate parallel processing with {len(image_paths)} images")
        
        # Run the comparison
        demo.compare_performance(image_paths)
        
        print(f"\n💡 Key Takeaways:")
        print(f"   • Tensor Parallelism: Allows using larger models across multiple GPUs")
        print(f"   • Data Parallelism: Processes multiple images simultaneously")
        print(f"   • Combined approach: Better resource utilization + faster throughput")
        print(f"   • Real-world benefit: Handle larger datasets more efficiently")
        
    except KeyboardInterrupt:
        print("\n🛑 Demo interrupted by user")
    except Exception as e:
        print(f"❌ Demo error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        demo.shutdown()


if __name__ == "__main__":
    main()