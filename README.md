# SGLang Learning Materials for Qwen2.5-VL

This repository contains comprehensive examples and tutorials for using SGLang with Qwen2.5-VL (Vision-Language model). The materials progress from basic setup to advanced features, providing practical examples for various use cases.

## 📁 Repository Structure

```
sglang_learn/
├── README.md                      # This documentation
├── LEARNING_GUIDE.md              # 📚 COMPREHENSIVE LEARNING GUIDE (START HERE!)
├── requirements.txt               # Python dependencies
├── basic_example.py               # Basic SGLang setup and text interactions
├── vision_example.py              # Vision-language capabilities
├── advanced_example.py            # Advanced features and optimization
├── server_manager.py              # Server management utilities
├── image_classification.py        # GPU parallel image classification system
├── parallel_processing_demo.py    # Simple parallel processing demonstration
├── sample_images/                 # Downloaded sample images for testing
└── demo_images/                   # Test images for parallel processing demo
```

## 🚀 Quick Start

### Prerequisites

1. **Environment Setup**
   ```bash
   # Activate conda environment (adjust based on your setup)
   conda activate python12  # or python11 based on your configuration
   
   # Install all dependencies at once
   pip install -r requirements.txt
   
   # Or install manually:
   pip install sglang[all] pillow pydantic requests psutil GPUtil pandas numpy
   ```

2. **Model Setup**
   - Ensure you have access to Qwen2.5-VL model
   - Either download locally or use HuggingFace model ID: `Qwen/Qwen2.5-VL-7B-Instruct`
   - Recommended: 8GB+ GPU memory for 7B model

3. **Start Learning**
   ```bash
   cd /home/shuhang/code/sglang_learn
   
   # Read the comprehensive learning guide first
   cat LEARNING_GUIDE.md
   
   # Then start with the basic example
   python basic_example.py
   ```

## 📚 Learning Materials Overview

🎓 **NEW: For the complete learning experience, see [LEARNING_GUIDE.md](LEARNING_GUIDE.md)**

This guide provides a structured learning path with detailed explanations of all concepts, exercises, and assessment criteria.

### 1. Basic Example (`basic_example.py`)
**Purpose**: Introduction to SGLang fundamentals
- Server setup and management
- Text-only chat completions
- Basic error handling
- Graceful shutdown

**Key Features**:
- Simple client wrapper class
- Signal handling for clean exits
- Temperature and parameter tuning
- Streaming and non-streaming responses

**Run**:
```bash
python basic_example.py
```

### 2. Vision Example (`vision_example.py`)
**Purpose**: Vision-language capabilities
- Image processing with text prompts
- Multiple image handling
- Various computer vision tasks

**Key Features**:
- Base64 image encoding
- Sample image downloading
- Image analysis and description
- Multi-image comparison
- Text extraction from images

**Run**:
```bash
python vision_example.py
```

### 3. Advanced Example (`advanced_example.py`)
**Purpose**: Sophisticated features and optimization
- Structured outputs with Pydantic models
- Batch processing
- Performance optimization
- Custom streaming handlers

**Key Features**:
- JSON schema validation
- Parallel image processing
- Performance metrics
- Optimization levels (speed/quality/balanced)
- Custom response handlers

**Run**:
```bash
python advanced_example.py
```

### 4. Server Manager (`server_manager.py`)
**Purpose**: Robust server management utility
- Lifecycle management
- Health monitoring
- Resource tracking
- Error recovery

**Key Features**:
- Context manager support
- Health checks
- Process monitoring
- Graceful shutdown
- Configuration management

**Run**:
```bash
python server_manager.py
```

### 5. Image Classification (`image_classification.py`)
**Purpose**: GPU parallel image classification system
- Tensor parallelism across multiple GPUs
- Data parallelism for batch processing
- Structured classification outputs
- Performance monitoring

**Key Features**:
- Multi-GPU tensor parallelism
- Concurrent image processing
- GPU utilization monitoring
- Batch classification with export
- Custom category classification

**Run**:
```bash
python image_classification.py
```

### 6. Parallel Processing Demo (`parallel_processing_demo.py`)
**Purpose**: Simple demonstration of parallel concepts
- Easy-to-understand parallel processing
- Performance comparison (sequential vs parallel)
- Core concepts without complexity

**Key Features**:
- Sequential vs parallel comparison
- Clear performance metrics
- Simplified classification
- Educational focus

**Run**:
```bash
python parallel_processing_demo.py
```

## 🛠️ Configuration

### Model Configuration
Edit the model path in each example:
```python
model_path = "Qwen/Qwen2.5-VL-7B-Instruct"  # HuggingFace
# or
model_path = "/path/to/local/model"  # Local path
```

### Server Configuration
Adjust server parameters as needed:
```python
SGLangServerManager(
    model_path="Qwen/Qwen2.5-VL-7B-Instruct",
    host="0.0.0.0",
    port=30000,
    mem_fraction=0.8,  # GPU memory fraction
    enable_multimodal=True,
    max_running_requests=200
)
```

### Performance Tuning
- **GPU Memory**: Adjust `mem_fraction` (0.0-1.0)
- **Concurrency**: Modify `max_running_requests`
- **Tensor Parallelism**: Set `tp_size` for multi-GPU setups
- **Data Parallelism**: Set `max_data_workers` for concurrent processing

## 🖼️ Image Processing

### Supported Formats
- JPEG, PNG, GIF, WebP
- Local files and URLs
- Base64 encoded images

### Example Tasks
- **Image Description**: Detailed scene analysis
- **Object Detection**: Identify and locate objects
- **Text Extraction**: OCR from images
- **Style Analysis**: Artistic and technical analysis
- **Image Comparison**: Multi-image analysis

### Sample Usage
```python
# Simple image analysis
response = vision_client.vision_chat(
    "Describe this image in detail",
    "path/to/image.jpg"
)

# Structured analysis
analysis = advanced_client.structured_vision_analysis(
    "path/to/image.jpg",
    ImageAnalysis  # Pydantic model
)
```

## ⚡ Performance Features

### Optimization Levels
- **Speed**: Low temperature, fewer tokens, optimized for latency
- **Quality**: Higher temperature, more tokens, optimized for output quality
- **Balanced**: Moderate settings for general use

### Batch Processing
Process multiple images in parallel:
```python
results = advanced_client.batch_image_processing(
    image_paths=["img1.jpg", "img2.jpg", "img3.jpg"],
    task_type="analysis",
    max_workers=3
)
```

### Streaming Responses
Real-time response streaming with custom handlers:
```python
def custom_handler(chunk, full_response):
    # Process each chunk as it arrives
    print(f"Words: {len(full_response.split())}", end="\r")

advanced_client.streaming_with_handler(
    prompt="Analyze this image",
    image_path="image.jpg",
    custom_handler=custom_handler
)
```

## 🔧 Troubleshooting

### Common Issues

1. **Server Startup Failures**
   - Check GPU memory availability
   - Verify model path is correct
   - Ensure no port conflicts
   - Check conda environment activation

2. **Out of Memory Errors**
   - Reduce `mem_fraction` parameter
   - Use smaller batch sizes
   - Consider model quantization

3. **Image Processing Errors**
   - Verify image file format
   - Check file permissions
   - Ensure image is not corrupted

4. **Performance Issues**
   - Monitor GPU utilization
   - Adjust `max_running_requests`
   - Use appropriate optimization level

### Debug Mode
Enable verbose logging:
```python
server_manager = SGLangServerManager(
    # ... other params
    custom_args={
        "log-level": "debug",
        "log-requests": True
    }
)
```

### Health Monitoring
Check server health:
```python
health = server_manager.health_check()
print(f"Server healthy: {health['healthy']}")
print(f"Errors: {health['errors']}")
```

## 📊 Performance Metrics

The advanced client tracks performance automatically:
```python
stats = advanced_client.get_performance_stats()
print(f"Requests: {stats['requests_made']}")
print(f"Avg time: {stats['avg_time_per_request']:.2f}s")
print(f"Tokens/sec: {stats['tokens_per_second']:.1f}")
print(f"Error rate: {stats['error_rate']:.2%}")
```

## 🖥️ GPU Parallel Processing

### Tensor Parallelism
Distribute the model across multiple GPUs:
```python
# Configure tensor parallelism
config = ClassificationConfig(
    tp_size=2,  # Use 2 GPUs
    mem_fraction=0.85
)

# Server automatically distributes model across GPUs
server_manager = SGLangServerManager(
    tp_size=2,  # Model spans 2 GPUs
    enable_multimodal=True
)
```

### Data Parallelism
Process multiple images simultaneously:
```python
# Batch classification with parallel workers
classification_system = ImageClassificationSystem(config)

# Process multiple images in parallel
batch_result = classification_system.classify_batch_data_parallel(
    image_paths=["img1.jpg", "img2.jpg", "img3.jpg"],
    max_workers=4  # 4 concurrent workers
)
```

### Combined Approach
- **Tensor Parallelism**: Model distributed across GPUs for larger capacity
- **Data Parallelism**: Multiple requests processed simultaneously
- **Result**: Better GPU utilization + faster throughput

## 🔗 API Reference

### SGLang Documentation
- [Official SGLang Docs](https://docs.sglang.ai/)
- [OpenAI API Completions](https://docs.sglang.ai/backend/openai_api_completions.html)
- [Vision APIs](https://docs.sglang.ai/backend/openai_api_vision.html)

### Qwen2.5-VL Model
- [Qwen2.5-VL on HuggingFace](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
- [Qwen Documentation](https://qwen.readthedocs.io/)

## 🤝 Contributing

Feel free to extend these examples with:
- Additional vision tasks
- Performance optimizations
- New analysis types
- Error handling improvements

## 📝 License

This learning material is provided as-is for educational purposes. Please respect the licenses of SGLang and Qwen2.5-VL models.

---

## 🏃‍♂️ Quick Command Summary

```bash
# Run all examples in order
python basic_example.py      # Basic text interactions
python vision_example.py     # Vision capabilities
python advanced_example.py           # Advanced features
python server_manager.py             # Server utilities
python image_classification.py       # GPU parallel classification
python parallel_processing_demo.py   # Simple parallel demo

# Quick parallel processing demo
python parallel_processing_demo.py   # Start here for parallel concepts

# Individual components
from server_manager import SGLangServerManager
from vision_example import SGLangVisionClient
from advanced_example import SGLangAdvancedClient
```

## 🎓 Enhanced Learning Features

**Every file now includes comprehensive educational comments:**

- **📝 200+ detailed comment blocks** explaining SGLang concepts
- **🔍 Step-by-step code walkthroughs** with learning objectives
- **💡 Best practices and troubleshooting tips** throughout
- **📊 Performance optimization guidance** with real examples
- **🎯 Practical exercises** for hands-on learning

**Start with [LEARNING_GUIDE.md](LEARNING_GUIDE.md) for the complete structured learning experience!**

Happy learning with SGLang and Qwen2.5-VL! 🚀