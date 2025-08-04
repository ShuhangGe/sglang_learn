#!/usr/bin/env python3
"""
Vision Example with SGLang and Qwen2.5-VL
=========================================

This script demonstrates the vision capabilities of Qwen2.5-VL using SGLang.
It covers image processing, multimodal conversations, and various vision tasks.

Prerequisites:
- SGLang installed with multimodal support
- PIL/Pillow for image processing: pip install pillow
- Sample images for testing
"""

import os
import sys
import base64
import io
from PIL import Image
import requests
from openai import OpenAI
from typing import List, Optional, Union
import signal
from server_manager import SGLangServerManager


class SGLangVisionClient:
    """
    Advanced SGLang client specifically designed for vision-language tasks.
    
    This class provides methods for processing images with text, handling
    multiple images, and performing various computer vision tasks.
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
        Encode an image file to base64 string.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            str: Base64 encoded image, or None if error
        """
        try:
            with open(image_path, "rb") as image_file:
                encoded = base64.b64encode(image_file.read()).decode('utf-8')
                return encoded
        except Exception as e:
            print(f"❌ Error encoding image {image_path}: {e}")
            return None
    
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
        Create a properly formatted message for vision tasks.
        
        Args:
            text_prompt: Text prompt/question about the image(s)
            image_paths: Single image path or list of image paths
            image_detail: Image detail level ("low", "high", "auto")
            
        Returns:
            List[dict]: Formatted message for the API
        """
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        
        content = [{"type": "text", "text": text_prompt}]
        
        for image_path in image_paths:
            if not os.path.exists(image_path):
                print(f"⚠️  Image not found: {image_path}")
                continue
                
            # Determine if it's a URL or local file
            if image_path.startswith(('http://', 'https://')):
                image_url = image_path
            else:
                # Encode local image to base64
                base64_image = self.encode_image_to_base64(image_path)
                if not base64_image:
                    continue
                    
                # Determine MIME type
                ext = os.path.splitext(image_path)[1].lower()
                mime_type = {
                    '.jpg': 'image/jpeg',
                    '.jpeg': 'image/jpeg', 
                    '.png': 'image/png',
                    '.gif': 'image/gif',
                    '.webp': 'image/webp'
                }.get(ext, 'image/jpeg')
                
                image_url = f"data:{mime_type};base64,{base64_image}"
            
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": image_url,
                    "detail": image_detail
                }
            })
        
        return [{"role": "user", "content": content}]
    
    def vision_chat(self, 
                   text_prompt: str,
                   image_paths: Union[str, List[str]],
                   temperature: float = 0.7,
                   max_tokens: int = 2048,
                   stream: bool = False) -> Optional[str]:
        """
        Perform vision-language chat with image(s) and text.
        
        Args:
            text_prompt: Text prompt/question about the image(s)
            image_paths: Single image path or list of image paths
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            
        Returns:
            str: Model response, or None if error
        """
        if not self.client:
            print("❌ Client not initialized")
            return None
        
        try:
            messages = self.create_vision_message(text_prompt, image_paths)
            
            print(f"🖼️  Processing {len(image_paths) if isinstance(image_paths, list) else 1} image(s)")
            print(f"💬 Prompt: {text_prompt[:100]}...")
            
            response = self.client.chat.completions.create(
                model=self.server_manager.model_path,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream
            )
            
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