#!/usr/bin/env python3
"""
Vision Example with SGLang and Qwen2.5-VL - Learning Guide
===========================================================

🎓 LEARNING OBJECTIVES:
After completing this example, you will understand:
1. How vision-language models work with SGLang
2. Image encoding and transmission to language models
3. Multimodal prompt construction (text + images)
4. Different types of vision tasks and applications
5. Best practices for handling images in production

🔍 WHAT ARE VISION-LANGUAGE MODELS?
Vision-Language Models (VLMs) like Qwen2.5-VL can process both text and images:
- They "see" images by converting them to visual tokens
- They understand spatial relationships and visual concepts
- They can answer questions about images, describe scenes, extract text, etc.
- They combine visual understanding with language generation

🏗️ HOW IMAGE PROCESSING WORKS:
1. IMAGE ENCODING: Images are encoded to base64 strings for API transmission
2. VISUAL TOKENIZATION: The model converts images to visual tokens
3. MULTIMODAL FUSION: Visual and text tokens are processed together
4. GENERATION: The model generates text responses based on both modalities

📊 COMMON VISION TASKS:
- Image Description: "What do you see in this image?"
- Visual Question Answering: "How many cars are in this photo?"
- Text Extraction (OCR): "What text is visible in this image?"
- Image Comparison: "What are the differences between these images?"
- Style Analysis: "Describe the artistic style of this painting"

Prerequisites:
- SGLang installed with multimodal support
- PIL/Pillow for image processing: pip install pillow
- Sample images for testing (automatically downloaded)
- Understanding of base64 encoding concepts
"""

# ================================================================================================
# IMPORTS FOR VISION PROCESSING
# ================================================================================================

import os       # File and directory operations
import sys      # System-specific parameters and functions
import base64   # 📚 CRITICAL: For encoding images to transmit over HTTP
import io       # Input/output operations for image handling
import requests # For downloading sample images
import signal   # For graceful shutdown handling

from typing import List, Optional, Union  # Type hints for better code clarity

# 🖼️ IMAGE PROCESSING
from PIL import Image  # Python Imaging Library for image manipulation

# 🌐 API CLIENT
from openai import OpenAI  # OpenAI client for SGLang communication

# 🔧 SERVER MANAGEMENT
from server_manager import SGLangServerManager  # Our custom server manager

# 💡 LEARNING NOTE: Why these specific imports?
# - base64: Essential for encoding images to send over HTTP APIs
# - PIL: Standard Python library for image processing and validation
# - requests: For downloading sample images from the internet
# - OpenAI: SGLang provides OpenAI-compatible APIs


class SGLangVisionClient:
    """
    🎓 LEARNING: Advanced Vision-Language Client
    
    This class demonstrates advanced SGLang patterns for vision tasks:
    1. Image encoding and transmission
    2. Multimodal prompt construction
    3. Different vision task types
    4. Multiple image handling
    5. Error handling for vision-specific issues
    
    🔍 WHY A SPECIALIZED VISION CLIENT?
    - Vision tasks have unique requirements (image encoding, multimodal prompts)
    - Different vision tasks need different prompt patterns
    - Image handling requires specific error handling
    - Performance optimization for image processing
    
    🏗️ VISION PROCESSING PIPELINE:
    1. Image validation and loading
    2. Base64 encoding for API transmission
    3. Multimodal prompt construction (text + image)
    4. API request with vision-specific parameters
    5. Response processing and interpretation
    """
    
    def __init__(self, server_manager: SGLangServerManager):
        """
        Initialize the vision client with a server manager.
        
        Args:
            server_manager: SGLangServerManager instance
        """
        self.server_manager = server_manager
        self.client = None
        
    def initialize_client(self) -> bool:
        """
        Initialize the OpenAI client after server is ready.
        
        Returns:
            bool: True if successful, False otherwise
        """
        if self.server_manager.is_server_running():
            self.client = OpenAI(
                base_url=self.server_manager.base_url, 
                api_key="EMPTY"
            )
            return True
        return False
    
    def encode_image_to_base64(self, image_path: str) -> Optional[str]:
        """
        🎓 LEARNING: Image to Base64 Encoding
        
        This is a CRITICAL function for vision-language models. Here's why:
        1. APIs transmit data as text, not binary files
        2. Base64 encoding converts binary image data to text
        3. This allows images to be sent over HTTP APIs
        4. SGLang expects images in base64 format for processing
        
        Args:
            image_path: Path to the image file
            
        Returns:
            str: Base64 encoded image, or None if error
            
        🔍 HOW BASE64 ENCODING WORKS:
        - Takes binary image data (JPEG, PNG, etc.)
        - Converts to ASCII text representation
        - Safe for transmission over text-based protocols
        - Can be decoded back to original image
        
        💡 PERFORMANCE NOTE:
        - Base64 increases data size by ~33%
        - Larger images = longer processing time
        - Consider resizing images for better performance
        """
        try:
            # 📁 LEARNING: File Reading in Binary Mode
            # Images are binary files, so we must open in "rb" (read binary) mode
            with open(image_path, "rb") as image_file:
                # 🔢 ENCODING PROCESS:
                # 1. Read binary image data
                # 2. Encode to base64 (returns bytes)
                # 3. Decode to UTF-8 string for JSON transmission
                encoded = base64.b64encode(image_file.read()).decode('utf-8')
                return encoded
                
        except FileNotFoundError:
            print(f"❌ Image file not found: {image_path}")
            return None
        except PermissionError:
            print(f"❌ Permission denied reading: {image_path}")
            return None
        except Exception as e:
            print(f"❌ Error encoding image {image_path}: {e}")
            return None
            
        # 💡 LEARNING TIP: Always handle file operations with proper error handling
        # Images can be corrupted, missing, or have permission issues
    
    def download_sample_image(self, url: str, filename: str) -> bool:
        """
        Download a sample image for testing.
        
        Args:
            url: Image URL
            filename: Local filename to save
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            print(f"📥 Downloading sample image: {filename}")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            os.makedirs("sample_images", exist_ok=True)
            filepath = os.path.join("sample_images", filename)
            
            with open(filepath, "wb") as f:
                f.write(response.content)
            
            print(f"✅ Image saved: {filepath}")
            return True
            
        except Exception as e:
            print(f"❌ Error downloading image: {e}")
            return False
    
    def create_vision_message(self, 
                            text_prompt: str, 
                            image_paths: Union[str, List[str]],
                            image_detail: str = "auto") -> List[dict]:
        """
        🎓 LEARNING: Multimodal Message Construction
        
        This function demonstrates how to properly format vision requests:
        1. Combine text and images in a single message
        2. Handle multiple images in one request
        3. Set appropriate image detail levels
        4. Format everything according to OpenAI's vision API standard
        
        Args:
            text_prompt: Text prompt/question about the image(s)
                        📚 Examples: "Describe this image", "What objects do you see?"
            image_paths: Single image path or list of image paths
                        📚 Can be local files or URLs
            image_detail: Image detail level ("low", "high", "auto")
                         📚 "high" = better quality but slower, "low" = faster but less detail
            
        Returns:
            List[dict]: Formatted message for the API
            
        🔍 MESSAGE FORMAT EXPLAINED:
        OpenAI vision API expects messages with mixed content:
        - Text content: {"type": "text", "text": "prompt"}
        - Image content: {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
        
        💡 WHY THIS FORMAT?
        - Standardized across different vision APIs
        - Allows mixing text and images flexibly
        - Supports multiple images in single request
        - Easy to extend with additional modalities
        """
        # 🔄 LEARNING: Input Normalization
        # Handle both single image (string) and multiple images (list)
        if isinstance(image_paths, str):
            image_paths = [image_paths]  # Convert single path to list for uniform processing
        
        # 📝 LEARNING: Message Content Structure
        # Start with text content, then add images
        content = [{"type": "text", "text": text_prompt}]
        
        # 💡 DESIGN PATTERN: Content is a list that can contain mixed types:
        # - Text elements: {"type": "text", "text": "..."}
        # - Image elements: {"type": "image_url", "image_url": {...}}
        
        # 🖼️ LEARNING: Image Processing Loop
        for image_path in image_paths:
            # 🔍 VALIDATION: Check if local file exists
            if not image_path.startswith(('http://', 'https://')) and not os.path.exists(image_path):
                print(f"⚠️  Image not found: {image_path}")
                continue
                
            # 🌐 LEARNING: URL vs Local File Handling
            if image_path.startswith(('http://', 'https://')):
                # For URLs, use directly (SGLang can fetch them)
                image_url = image_path
                
            else:
                # 📁 LOCAL FILE PROCESSING
                # Encode local image to base64 for transmission
                base64_image = self.encode_image_to_base64(image_path)
                if not base64_image:
                    continue  # Skip if encoding failed
                    
                # 🏷️ LEARNING: MIME Type Detection
                # Different image formats need proper MIME types for data URLs
                ext = os.path.splitext(image_path)[1].lower()
                mime_type = {
                    '.jpg': 'image/jpeg',
                    '.jpeg': 'image/jpeg', 
                    '.png': 'image/png',
                    '.gif': 'image/gif',
                    '.webp': 'image/webp'
                }.get(ext, 'image/jpeg')  # Default to JPEG if unknown
                
                # 🔗 DATA URL FORMAT
                # "data:MIME_TYPE;base64,BASE64_DATA" is the standard format
                image_url = f"data:{mime_type};base64,{base64_image}"
                
                # 💡 WHY DATA URLs?
                # - Embed image data directly in the request
                # - No need for separate file uploads
                # - Works with any image format
            
            # 📋 LEARNING: Image Content Construction
            # Add image to content list in OpenAI vision format
            content.append({
                "type": "image_url",           # Indicates this is an image
                "image_url": {
                    "url": image_url,          # Data URL or HTTP URL
                    "detail": image_detail     # Processing detail level
                }
            })
            
            # 💡 DETAIL LEVELS EXPLAINED:
            # - "low": 512px, faster processing, good for simple tasks
            # - "high": Higher resolution, slower but more detailed analysis
            # - "auto": SGLang chooses based on image and task
        
        # 💬 LEARNING: Final Message Format
        # Return in OpenAI chat format with mixed content
        return [{"role": "user", "content": content}]
        
        # 🔍 FINAL MESSAGE STRUCTURE:
        # [
        #   {
        #     "role": "user",
        #     "content": [
        #       {"type": "text", "text": "What do you see?"},
        #       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
        #     ]
        #   }
        # ]
    
    def vision_chat(self, 
                   text_prompt: str,
                   image_paths: Union[str, List[str]],
                   temperature: float = 0.7,
                   max_tokens: int = 2048,
                   stream: bool = False) -> Optional[str]:
        """
        🎓 LEARNING: Vision-Language Chat Implementation
        
        This is the core function that demonstrates how to:
        1. Combine text prompts with images
        2. Send multimodal requests to SGLang
        3. Handle vision-specific responses
        4. Process both streaming and batch responses
        
        Args:
            text_prompt: Text prompt/question about the image(s)
                        📚 Examples: "Describe this image", "What objects do you see?"
            image_paths: Single image path or list of image paths
                        📚 Can be local files: "image.jpg" or URLs: "https://..."
            temperature: Sampling temperature (0.0-2.0)
                        📚 Lower for factual descriptions, higher for creative interpretations
            max_tokens: Maximum tokens to generate
                       📚 Vision responses can be long, so allow adequate tokens
            stream: Whether to stream the response
                   📚 Good for user experience with long descriptions
            
        Returns:
            str: Model response, or None if error
            
        🔍 VISION CHAT WORKFLOW:
        1. Create multimodal message (text + images)
        2. Send to SGLang via OpenAI-compatible API
        3. Model processes images and text together
        4. Generate text response based on visual understanding
        5. Return formatted response
        
        💡 VISION-SPECIFIC CONSIDERATIONS:
        - Images increase processing time significantly
        - Larger images = longer processing time
        - Multiple images = even longer processing time
        - Vision models are more resource-intensive than text-only
        """
        if not self.client:
            print("❌ Client not initialized")
            return None
        
        try:
            # 🔧 LEARNING: Multimodal Message Creation
            # Convert text + images into proper API format
            messages = self.create_vision_message(text_prompt, image_paths)
            
            # 📊 PROGRESS FEEDBACK
            num_images = len(image_paths) if isinstance(image_paths, list) else 1
            print(f"🖼️  Processing {num_images} image(s)")
            print(f"💬 Prompt: {text_prompt[:100]}...")
            
            # 🌐 LEARNING: Vision API Request
            # Same API as text-only, but with multimodal messages
            response = self.client.chat.completions.create(
                model=self.server_manager.model_path,  # Must be a vision-capable model
                messages=messages,                      # Multimodal messages (text + images)
                temperature=temperature,               # Lower for factual, higher for creative
                max_tokens=max_tokens,                # Vision responses can be lengthy
                stream=stream                         # Streaming for better UX
            )
            
            # 💡 PERFORMANCE NOTES:
            # - Vision processing is much slower than text-only
            # - Processing time scales with image size and number
            # - Consider using lower image detail for faster responses
            
            if stream:
                print("📝 Streaming response:")
                full_response = ""
                for chunk in response:
                    if chunk.choices[0].delta.content:
                        content = chunk.choices[0].delta.content
                        print(content, end="", flush=True)
                        full_response += content
                print()  # New line after streaming
                return full_response
            else:
                result = response.choices[0].message.content
                print(f"📝 Response: {result}")
                return result
                
        except Exception as e:
            print(f"❌ Error in vision chat: {e}")
            return None
    
    def analyze_image(self, image_path: str, analysis_type: str = "general") -> Optional[str]:
        """
        Analyze an image with predefined prompts for common tasks.
        
        Args:
            image_path: Path to the image file
            analysis_type: Type of analysis ("general", "detailed", "objects", "text", "style")
            
        Returns:
            str: Analysis result, or None if error
        """
        prompts = {
            "general": "Describe this image in detail. What do you see?",
            "detailed": "Provide a comprehensive analysis of this image including objects, people, setting, colors, composition, and mood.",
            "objects": "List all objects you can identify in this image, including their positions and relationships.",
            "text": "Extract and transcribe any text visible in this image. If no text is present, say 'No text detected'.",
            "style": "Analyze the artistic style, composition, lighting, and visual techniques used in this image.",
            "technical": "Analyze the technical aspects: lighting conditions, image quality, composition rules, and photographic techniques."
        }
        
        prompt = prompts.get(analysis_type, prompts["general"])
        return self.vision_chat(prompt, image_path, temperature=0.3)
    
    def compare_images(self, image_paths: List[str], comparison_aspect: str = "general") -> Optional[str]:
        """
        Compare multiple images.
        
        Args:
            image_paths: List of image paths to compare
            comparison_aspect: Aspect to compare ("general", "style", "content", "quality")
            
        Returns:
            str: Comparison result, or None if error
        """
        if len(image_paths) < 2:
            print("❌ Need at least 2 images for comparison")
            return None
        
        prompts = {
            "general": f"Compare these {len(image_paths)} images. What are the similarities and differences?",
            "style": f"Compare the artistic styles of these {len(image_paths)} images. Analyze composition, color palette, and visual techniques.",
            "content": f"Compare the content and subjects of these {len(image_paths)} images. What objects, people, or scenes do they show?",
            "quality": f"Compare the technical quality of these {len(image_paths)} images including resolution, lighting, and clarity."
        }
        
        prompt = prompts.get(comparison_aspect, prompts["general"])
        return self.vision_chat(prompt, image_paths, temperature=0.3)


def setup_sample_images():
    """Download sample images for testing if they don't exist."""
    sample_urls = {
        "cat.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/400px-Cat03.jpg",
        "cityscape.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/New_york_times_square-terabass.jpg/400px-New_york_times_square-terabass.jpg",
        "nature.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/5/50/Vd-Ld-SunFlowers.jpg/400px-Vd-Ld-SunFlowers.jpg"
    }
    
    os.makedirs("sample_images", exist_ok=True)
    
    for filename, url in sample_urls.items():
        filepath = os.path.join("sample_images", filename)
        if not os.path.exists(filepath):
            try:
                print(f"📥 Downloading sample image: {filename}")
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                
                with open(filepath, "wb") as f:
                    f.write(response.content)
                print(f"✅ Downloaded: {filepath}")
            except Exception as e:
                print(f"❌ Failed to download {filename}: {e}")


def main():
    """
    Main function demonstrating vision capabilities with SGLang and Qwen2.5-VL.
    """
    print("🔍 SGLang Vision Example with Qwen2.5-VL")
    print("=" * 50)
    
    # Initialize server manager
    server_manager = SGLangServerManager(
        model_path="Qwen/Qwen2.5-VL-7B-Instruct",
        port=30000,
        enable_multimodal=True
    )
    
    # Initialize vision client
    vision_client = SGLangVisionClient(server_manager)
    
    try:
        # Start server
        if not server_manager.start_server():
            print("❌ Failed to start server")
            return
        
        # Initialize client
        if not vision_client.initialize_client():
            print("❌ Failed to initialize client")
            return
        
        # Setup sample images
        setup_sample_images()
        
        # Example 1: Basic image description
        print("\n" + "="*50)
        print("🖼️  Example 1: Basic Image Description")
        cat_image = "sample_images/cat.jpg"
        if os.path.exists(cat_image):
            vision_client.vision_chat(
                "Describe this image in detail. What animal do you see and what is it doing?",
                cat_image
            )
        
        # Example 2: Detailed image analysis
        print("\n" + "="*50)
        print("🔍 Example 2: Detailed Image Analysis")
        cityscape_image = "sample_images/cityscape.jpg"
        if os.path.exists(cityscape_image):
            vision_client.analyze_image(cityscape_image, "detailed")
        
        # Example 3: Text extraction
        print("\n" + "="*50)
        print("📝 Example 3: Text Extraction")
        # Try to extract text from cityscape (likely has signs)
        if os.path.exists(cityscape_image):
            vision_client.analyze_image(cityscape_image, "text")
        
        # Example 4: Multiple image comparison
        print("\n" + "="*50)
        print("⚖️  Example 4: Image Comparison")
        available_images = [
            img for img in ["sample_images/cat.jpg", "sample_images/cityscape.jpg", "sample_images/nature.jpg"]
            if os.path.exists(img)
        ]
        
        if len(available_images) >= 2:
            vision_client.compare_images(available_images[:2], "content")
        
        # Example 5: Creative vision task
        print("\n" + "="*50)
        print("🎨 Example 5: Creative Vision Task")
        nature_image = "sample_images/nature.jpg"
        if os.path.exists(nature_image):
            vision_client.vision_chat(
                "Write a short poem inspired by this image. Capture the mood and visual elements.",
                nature_image,
                temperature=0.8  # Higher temperature for creativity
            )
        
        # Example 6: Technical analysis
        print("\n" + "="*50)
        print("⚙️  Example 6: Technical Photo Analysis")
        if os.path.exists(cat_image):
            vision_client.analyze_image(cat_image, "technical")
        
        # Example 7: Multi-turn conversation
        print("\n" + "="*50)
        print("💬 Example 7: Multi-turn Vision Conversation")
        if os.path.exists(nature_image):
            # First turn
            response1 = vision_client.vision_chat(
                "What flowers do you see in this image?",
                nature_image
            )
            
            # Follow-up (would need conversation context management for real multi-turn)
            if response1:
                vision_client.vision_chat(
                    "Based on the flowers you identified, what season might this photo have been taken in?",
                    nature_image
                )
        
        print("\n" + "="*50)
        print("✅ Vision examples completed successfully!")
        print("💡 Next steps: Try advanced_example.py for more complex features")
        
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
    finally:
        # Clean shutdown
        server_manager.stop_server()


if __name__ == "__main__":
    main()