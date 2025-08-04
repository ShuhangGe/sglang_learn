#!/usr/bin/env python3
"""
Advanced SGLang Example with Qwen2.5-VL
=======================================

This script demonstrates advanced features of SGLang including:
- Structured outputs (JSON, regex patterns)
- Batch processing
- Streaming with custom handlers
- Performance optimization
- Custom sampling parameters
- Error handling and recovery

Prerequisites:
- SGLang with all dependencies
- pydantic for structured outputs: pip install pydantic
"""

import os
import sys
import json
import time
import asyncio
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field
from openai import OpenAI
import signal
from concurrent.futures import ThreadPoolExecutor, as_completed
from server_manager import SGLangServerManager


# Pydantic models for structured outputs
class ImageAnalysis(BaseModel):
    """Structured output model for image analysis."""
    objects: List[str] = Field(description="List of objects detected in the image")
    scene_type: str = Field(description="Type of scene (indoor, outdoor, portrait, etc.)")
    dominant_colors: List[str] = Field(description="List of dominant colors")
    mood: str = Field(description="Overall mood or atmosphere")
    confidence: float = Field(description="Confidence score from 0.0 to 1.0")
    description: str = Field(description="Brief description of the image")


class ComparisonResult(BaseModel):
    """Structured output for image comparison."""
    similarities: List[str] = Field(description="List of similarities between images")
    differences: List[str] = Field(description="List of differences between images")
    overall_similarity_score: float = Field(description="Similarity score from 0.0 to 1.0")
    recommendation: str = Field(description="Recommendation based on comparison")


class TextExtraction(BaseModel):
    """Structured output for text extraction."""
    extracted_text: str = Field(description="All text found in the image")
    text_regions: List[Dict[str, Any]] = Field(description="Text regions with positions")
    language_detected: str = Field(description="Detected language of the text")
    confidence: float = Field(description="Confidence in text extraction")


class SGLangAdvancedClient:
    """
    Advanced SGLang client with sophisticated features.
    
    This class provides advanced functionality including structured outputs,
    batch processing, streaming with custom handlers, and performance optimization.
    """
    
    def __init__(self, server_manager: SGLangServerManager):
        """
        Initialize the advanced client.
        
        Args:
            server_manager: SGLangServerManager instance
        """
        self.server_manager = server_manager
        self.client = None
        self.performance_stats = {
            "requests_made": 0,
            "total_tokens": 0,
            "total_time": 0.0,
            "errors": 0
        }
    
    def initialize_client(self) -> bool:
        """Initialize the OpenAI client."""
        if self.server_manager.is_server_running():
            self.client = OpenAI(
                base_url=self.server_manager.base_url,
                api_key="EMPTY"
            )
            return True
        return False
    
    def structured_vision_analysis(self, 
                                 image_path: str,
                                 response_model: BaseModel,
                                 custom_prompt: Optional[str] = None) -> Optional[BaseModel]:
        """
        Perform structured image analysis with Pydantic models.
        
        Args:
            image_path: Path to the image
            response_model: Pydantic model class for structured output
            custom_prompt: Custom prompt (optional)
            
        Returns:
            Parsed Pydantic model instance or None if error
        """
        if not self.client:
            print("❌ Client not initialized")
            return None
        
        try:
            # Create vision message
            from vision_example import SGLangVisionClient
            vision_client = SGLangVisionClient(self.server_manager)
            vision_client.client = self.client
            
            # Determine prompt based on model type
            if response_model == ImageAnalysis:
                prompt = custom_prompt or """
                Analyze this image and provide a structured response with:
                - All objects you can identify
                - The type of scene
                - Dominant colors
                - Overall mood/atmosphere
                - Your confidence in the analysis (0.0-1.0)
                - A brief description
                
                Respond in valid JSON format matching the schema.
                """
            elif response_model == TextExtraction:
                prompt = custom_prompt or """
                Extract all text from this image and provide:
                - The extracted text
                - Information about text regions
                - Detected language
                - Confidence in extraction (0.0-1.0)
                
                Respond in valid JSON format.
                """
            else:
                prompt = custom_prompt or "Analyze this image and respond in JSON format."
            
            # Add JSON format instruction
            prompt += "\n\nIMPORTANT: Respond ONLY with valid JSON that matches the required schema. No additional text."
            
            start_time = time.time()
            
            response = vision_client.vision_chat(
                prompt,
                image_path,
                temperature=0.1,  # Low temperature for structured output
                max_tokens=1024
            )
            
            if response:
                # Update performance stats
                self.performance_stats["requests_made"] += 1
                self.performance_stats["total_time"] += time.time() - start_time
                
                # Try to parse JSON
                try:
                    # Clean the response (remove any markdown formatting)
                    json_text = response.strip()
                    if json_text.startswith("```json"):
                        json_text = json_text[7:]
                    if json_text.endswith("```"):
                        json_text = json_text[:-3]
                    json_text = json_text.strip()
                    
                    # Parse JSON
                    json_data = json.loads(json_text)
                    
                    # Create Pydantic model instance
                    result = response_model(**json_data)
                    print(f"✅ Structured analysis completed: {type(result).__name__}")
                    return result
                    
                except json.JSONDecodeError as e:
                    print(f"❌ JSON parsing error: {e}")
                    print(f"Raw response: {response[:200]}...")
                    self.performance_stats["errors"] += 1
                    return None
                except Exception as e:
                    print(f"❌ Model validation error: {e}")
                    self.performance_stats["errors"] += 1
                    return None
            
            return None
            
        except Exception as e:
            print(f"❌ Error in structured analysis: {e}")
            self.performance_stats["errors"] += 1
            return None
    
    def batch_image_processing(self, 
                             image_paths: List[str],
                             task_type: str = "analysis",
                             max_workers: int = 3) -> List[Dict[str, Any]]:
        """
        Process multiple images in parallel.
        
        Args:
            image_paths: List of image paths
            task_type: Type of task ("analysis", "description", "text_extraction")
            max_workers: Maximum number of parallel workers
            
        Returns:
            List of results for each image
        """
        if not self.client:
            print("❌ Client not initialized")
            return []
        
        print(f"🔄 Processing {len(image_paths)} images in parallel (max_workers={max_workers})")
        
        def process_single_image(image_path: str) -> Dict[str, Any]:
            """Process a single image."""
            try:
                start_time = time.time()
                
                if task_type == "analysis":
                    result = self.structured_vision_analysis(image_path, ImageAnalysis)
                    return {
                        "image_path": image_path,
                        "result": result.model_dump() if result else None,
                        "success": result is not None,
                        "processing_time": time.time() - start_time,
                        "error": None
                    }
                elif task_type == "text_extraction":
                    result = self.structured_vision_analysis(image_path, TextExtraction)
                    return {
                        "image_path": image_path,
                        "result": result.model_dump() if result else None,
                        "success": result is not None,
                        "processing_time": time.time() - start_time,
                        "error": None
                    }
                else:  # description
                    from vision_example import SGLangVisionClient
                    vision_client = SGLangVisionClient(self.server_manager)
                    vision_client.client = self.client
                    
                    description = vision_client.vision_chat(
                        "Provide a detailed description of this image.",
                        image_path,
                        temperature=0.3
                    )
                    
                    return {
                        "image_path": image_path,
                        "result": {"description": description},
                        "success": description is not None,
                        "processing_time": time.time() - start_time,
                        "error": None
                    }
                    
            except Exception as e:
                return {
                    "image_path": image_path,
                    "result": None,
                    "success": False,
                    "processing_time": 0,
                    "error": str(e)
                }
        
        # Use ThreadPoolExecutor for parallel processing
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_image = {
                executor.submit(process_single_image, img_path): img_path 
                for img_path in image_paths
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_image):
                img_path = future_to_image[future]
                try:
                    result = future.result()
                    results.append(result)
                    status = "✅" if result["success"] else "❌"
                    print(f"{status} {os.path.basename(img_path)}: {result['processing_time']:.2f}s")
                except Exception as e:
                    print(f"❌ {os.path.basename(img_path)}: {e}")
                    results.append({
                        "image_path": img_path,
                        "result": None,
                        "success": False,
                        "processing_time": 0,
                        "error": str(e)
                    })
        
        # Sort results by original order
        results.sort(key=lambda x: image_paths.index(x["image_path"]))
        
        # Print summary
        successful = sum(1 for r in results if r["success"])
        total_time = sum(r["processing_time"] for r in results)
        print(f"\n📊 Batch Processing Summary:")
        print(f"   Successful: {successful}/{len(image_paths)}")
        print(f"   Total time: {total_time:.2f}s")
        print(f"   Average time per image: {total_time/len(image_paths):.2f}s")
        
        return results
    
    def streaming_with_handler(self, 
                             prompt: str,
                             image_path: Optional[str] = None,
                             custom_handler: Optional[callable] = None) -> str:
        """
        Streaming response with custom content handler.
        
        Args:
            prompt: Text prompt
            image_path: Optional image path for vision tasks
            custom_handler: Custom function to process each chunk
            
        Returns:
            Complete response text
        """
        if not self.client:
            print("❌ Client not initialized")
            return ""
        
        def default_handler(chunk_content: str, full_response: str) -> None:
            """Default handler that prints with typing effect."""
            print(chunk_content, end="", flush=True)
        
        handler = custom_handler or default_handler
        
        try:
            if image_path:
                # Vision streaming
                from vision_example import SGLangVisionClient
                vision_client = SGLangVisionClient(self.server_manager)
                messages = vision_client.create_vision_message(prompt, image_path)
            else:
                # Text-only streaming
                messages = [{"role": "user", "content": prompt}]
            
            print("🌊 Starting streaming response...")
            
            response = self.client.chat.completions.create(
                model=self.server_manager.model_path,
                messages=messages,
                temperature=0.7,
                stream=True
            )
            
            full_response = ""
            for chunk in response:
                if chunk.choices[0].delta.content:
                    chunk_content = chunk.choices[0].delta.content
                    full_response += chunk_content
                    handler(chunk_content, full_response)
            
            print()  # New line after streaming
            return full_response
            
        except Exception as e:
            print(f"❌ Error in streaming: {e}")
            return ""
    
    def performance_optimized_request(self, 
                                    prompt: str,
                                    image_path: Optional[str] = None,
                                    optimization_level: str = "balanced") -> Optional[str]:
        """
        Make performance-optimized requests with different settings.
        
        Args:
            prompt: Text prompt
            image_path: Optional image path
            optimization_level: "speed", "quality", or "balanced"
            
        Returns:
            Response text or None if error
        """
        if not self.client:
            print("❌ Client not initialized")
            return None
        
        # Define optimization parameters
        optimization_params = {
            "speed": {
                "temperature": 0.3,
                "max_tokens": 512,
                "top_p": 0.8,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0
            },
            "quality": {
                "temperature": 0.7,
                "max_tokens": 2048,
                "top_p": 0.95,
                "frequency_penalty": 0.1,
                "presence_penalty": 0.1
            },
            "balanced": {
                "temperature": 0.5,
                "max_tokens": 1024,
                "top_p": 0.9,
                "frequency_penalty": 0.05,
                "presence_penalty": 0.05
            }
        }
        
        params = optimization_params.get(optimization_level, optimization_params["balanced"])
        
        try:
            start_time = time.time()
            
            if image_path:
                from vision_example import SGLangVisionClient
                vision_client = SGLangVisionClient(self.server_manager)
                messages = vision_client.create_vision_message(prompt, image_path)
            else:
                messages = [{"role": "user", "content": prompt}]
            
            print(f"⚡ Making {optimization_level} optimized request...")
            
            response = self.client.chat.completions.create(
                model=self.server_manager.model_path,
                messages=messages,
                **params
            )
            
            result = response.choices[0].message.content
            processing_time = time.time() - start_time
            
            print(f"⏱️  Processing time: {processing_time:.2f}s")
            print(f"📊 Tokens: {response.usage.total_tokens}")
            print(f"🎯 Optimization: {optimization_level}")
            
            # Update performance stats
            self.performance_stats["requests_made"] += 1
            self.performance_stats["total_tokens"] += response.usage.total_tokens
            self.performance_stats["total_time"] += processing_time
            
            return result
            
        except Exception as e:
            print(f"❌ Error in optimized request: {e}")
            self.performance_stats["errors"] += 1
            return None
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance statistics."""
        stats = self.performance_stats.copy()
        if stats["requests_made"] > 0:
            stats["avg_time_per_request"] = stats["total_time"] / stats["requests_made"]
            stats["avg_tokens_per_request"] = stats["total_tokens"] / stats["requests_made"]
            stats["tokens_per_second"] = stats["total_tokens"] / stats["total_time"] if stats["total_time"] > 0 else 0
            stats["error_rate"] = stats["errors"] / stats["requests_made"]
        
        return stats


def main():
    """
    Main function demonstrating advanced SGLang features.
    """
    print("🚀 SGLang Advanced Features Example")
    print("=" * 50)
    
    # Initialize server manager
    server_manager = SGLangServerManager(
        model_path="Qwen/Qwen2.5-VL-7B-Instruct",
        port=30000,
        enable_multimodal=True
    )
    
    # Initialize advanced client
    advanced_client = SGLangAdvancedClient(server_manager)
    
    try:
        # Start server
        if not server_manager.start_server():
            print("❌ Failed to start server")
            return
        
        # Initialize client
        if not advanced_client.initialize_client():
            print("❌ Failed to initialize client")
            return
        
        # Ensure sample images exist
        from vision_example import setup_sample_images
        setup_sample_images()
        
        # Example 1: Structured image analysis
        print("\n" + "="*50)
        print("📋 Example 1: Structured Image Analysis")
        cat_image = "sample_images/cat.jpg"
        if os.path.exists(cat_image):
            analysis = advanced_client.structured_vision_analysis(
                cat_image, 
                ImageAnalysis
            )
            if analysis:
                print(f"📊 Analysis Results:")
                print(f"   Objects: {analysis.objects}")
                print(f"   Scene: {analysis.scene_type}")
                print(f"   Colors: {analysis.dominant_colors}")
                print(f"   Mood: {analysis.mood}")
                print(f"   Confidence: {analysis.confidence}")
        
        # Example 2: Batch processing
        print("\n" + "="*50)
        print("🔄 Example 2: Batch Image Processing")
        available_images = [
            img for img in ["sample_images/cat.jpg", "sample_images/cityscape.jpg", "sample_images/nature.jpg"]
            if os.path.exists(img)
        ]
        
        if available_images:
            batch_results = advanced_client.batch_image_processing(
                available_images,
                task_type="analysis",
                max_workers=2
            )
            
            print(f"\n📈 Batch Results Summary:")
            for result in batch_results:
                success_icon = "✅" if result["success"] else "❌"
                image_name = os.path.basename(result["image_path"])
                print(f"   {success_icon} {image_name}: {result['processing_time']:.2f}s")
        
        # Example 3: Performance optimization comparison
        print("\n" + "="*50)
        print("⚡ Example 3: Performance Optimization Comparison")
        test_prompt = "Describe the visual elements and composition of this image in detail."
        
        if os.path.exists(cat_image):
            for opt_level in ["speed", "balanced", "quality"]:
                print(f"\n🎯 Testing {opt_level} optimization:")
                advanced_client.performance_optimized_request(
                    test_prompt,
                    cat_image,
                    opt_level
                )
        
        # Example 4: Streaming with custom handler
        print("\n" + "="*50)
        print("🌊 Example 4: Streaming with Custom Handler")
        
        def word_count_handler(chunk: str, full_response: str):
            """Custom handler that shows word count."""
            print(chunk, end="", flush=True)
            if len(full_response) % 50 == 0:  # Every 50 characters
                word_count = len(full_response.split())
                print(f" [{word_count} words]", end="", flush=True)
        
        nature_image = "sample_images/nature.jpg"
        if os.path.exists(nature_image):
            advanced_client.streaming_with_handler(
                "Write a creative story inspired by this image. Make it engaging and vivid.",
                nature_image,
                word_count_handler
            )
        
        # Example 5: Text extraction with structured output
        print("\n" + "="*50)
        print("📝 Example 5: Structured Text Extraction")
        cityscape_image = "sample_images/cityscape.jpg"
        if os.path.exists(cityscape_image):
            text_extraction = advanced_client.structured_vision_analysis(
                cityscape_image,
                TextExtraction
            )
            if text_extraction:
                print(f"📄 Text Extraction Results:")
                print(f"   Extracted: {text_extraction.extracted_text[:100]}...")
                print(f"   Language: {text_extraction.language_detected}")
                print(f"   Confidence: {text_extraction.confidence}")
        
        # Example 6: Performance statistics
        print("\n" + "="*50)
        print("📊 Example 6: Performance Statistics")
        stats = advanced_client.get_performance_stats()
        print(f"📈 Performance Summary:")
        print(f"   Requests made: {stats['requests_made']}")
        print(f"   Total tokens: {stats['total_tokens']}")
        print(f"   Total time: {stats['total_time']:.2f}s")
        print(f"   Average time per request: {stats.get('avg_time_per_request', 0):.2f}s")
        print(f"   Tokens per second: {stats.get('tokens_per_second', 0):.1f}")
        print(f"   Error rate: {stats.get('error_rate', 0):.2%}")
        
        print("\n" + "="*50)
        print("✅ Advanced examples completed successfully!")
        print("💡 Check out the structured outputs and performance metrics above")
        
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
    finally:
        # Clean shutdown
        server_manager.stop_server()


if __name__ == "__main__":
    main()