#!/usr/bin/env python3
"""
Basic SGLang Example with Qwen2.5-VL
====================================

This script demonstrates the fundamental usage of SGLang with Qwen2.5-VL model.
It covers basic server setup, text-only interactions, and simple error handling.

Prerequisites:
- SGLang installed: pip install sglang[all]
- Qwen2.5-VL model available locally or via HuggingFace
- Sufficient GPU memory (recommended: 8GB+ for 7B model)
"""

import os
import sys
import time
import subprocess
import requests
from openai import OpenAI
from typing import Optional
import signal


class SGLangBasicClient:
    """
    A wrapper class for basic SGLang operations with Qwen2.5-VL.
    
    This class handles server management and provides simple methods
    for text-based interactions with the vision-language model.
    """
    
    def __init__(self, 
                 model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                 host: str = "0.0.0.0", 
                 port: int = 30000,
                 mem_fraction: float = 0.8):
        """
        Initialize the SGLang client.
        
        Args:
            model_path: Path to the model (local path or HuggingFace model ID)
            host: Server host address
            port: Server port
            mem_fraction: GPU memory fraction to use (0.0-1.0)
        """
        self.model_path = model_path
        self.host = host
        self.port = port
        self.mem_fraction = mem_fraction
        self.server_process = None
        self.client = None
        self.base_url = f"http://{host}:{port}/v1"
        
    def start_server(self, timeout: int = 300) -> bool:
        """
        Start the SGLang server with Qwen2.5-VL model.
        
        Args:
            timeout: Maximum time to wait for server startup (seconds)
            
        Returns:
            bool: True if server started successfully, False otherwise
        """
        print(f"🚀 Starting SGLang server with model: {self.model_path}")
        
        # Build the server command
        cmd = [
            "python", "-m", "sglang.launch_server",
            "--model-path", self.model_path,
            "--host", self.host,
            "--port", str(self.port),
            "--mem-fraction-static", str(self.mem_fraction),
            "--enable-multimodal",  # Essential for vision models
        ]
        
        try:
            # Start the server process
            self.server_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            print(f"📡 Server starting on {self.host}:{self.port}...")
            print("⏳ Waiting for server to initialize...")
            
            # Wait for server to be ready
            if self._wait_for_server(timeout):
                print("✅ Server is ready!")
                # Initialize OpenAI client
                self.client = OpenAI(base_url=self.base_url, api_key="EMPTY")
                return True
            else:
                print("❌ Server failed to start within timeout")
                self.stop_server()
                return False
                
        except Exception as e:
            print(f"❌ Failed to start server: {e}")
            return False
    
    def _wait_for_server(self, timeout: int) -> bool:
        """
        Wait for the server to become ready by polling the health endpoint.
        
        Args:
            timeout: Maximum time to wait (seconds)
            
        Returns:
            bool: True if server becomes ready, False if timeout
        """
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            try:
                response = requests.get(f"{self.base_url}/models", timeout=5)
                if response.status_code == 200:
                    return True
            except requests.exceptions.RequestException:
                pass
            
            time.sleep(2)
            print(".", end="", flush=True)
        
        print()  # New line after dots
        return False
    
    def stop_server(self):
        """Stop the SGLang server gracefully."""
        if self.server_process:
            print("🛑 Stopping SGLang server...")
            try:
                # Try graceful shutdown first
                self.server_process.terminate()
                
                # Wait a bit for graceful shutdown
                try:
                    self.server_process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    # Force kill if graceful shutdown fails
                    print("⚠️  Forcing server shutdown...")
                    self.server_process.kill()
                    self.server_process.wait()
                    
                print("✅ Server stopped")
            except Exception as e:
                print(f"⚠️  Error stopping server: {e}")
            
            self.server_process = None
            self.client = None
    
    def chat_completion(self, 
                       message: str, 
                       temperature: float = 0.7,
                       max_tokens: int = 2048,
                       stream: bool = False) -> Optional[str]:
        """
        Perform a simple chat completion with text input.
        
        Args:
            message: User message/prompt
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            
        Returns:
            str: Model response, or None if error
        """
        if not self.client:
            print("❌ Client not initialized. Start server first.")
            return None
        
        try:
            print(f"💬 Sending message: {message[:100]}...")
            
            response = self.client.chat.completions.create(
                model=self.model_path,
                messages=[{"role": "user", "content": message}],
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
            print(f"❌ Error in chat completion: {e}")
            return None
    
    def get_model_info(self) -> Optional[dict]:
        """
        Get information about the loaded model.
        
        Returns:
            dict: Model information, or None if error
        """
        if not self.client:
            print("❌ Client not initialized. Start server first.")
            return None
        
        try:
            models = self.client.models.list()
            if models.data:
                model_info = models.data[0]
                print(f"📊 Model Info:")
                print(f"   ID: {model_info.id}")
                print(f"   Object: {model_info.object}")
                print(f"   Created: {model_info.created}")
                return model_info.model_dump()
            return None
            
        except Exception as e:
            print(f"❌ Error getting model info: {e}")
            return None


def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully."""
    print("\n🛑 Received interrupt signal. Shutting down...")
    if 'sglang_client' in globals() and sglang_client.server_process:
        sglang_client.stop_server()
    sys.exit(0)


def main():
    """
    Main function demonstrating basic SGLang usage.
    
    This example shows:
    1. Server initialization
    2. Basic text chat
    3. Model information retrieval
    4. Graceful shutdown
    """
    # Set up signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    
    # Initialize SGLang client
    # Note: Adjust model_path based on your setup
    global sglang_client
    sglang_client = SGLangBasicClient(
        model_path="Qwen/Qwen2.5-VL-7B-Instruct",  # Adjust this path
        port=30000,
        mem_fraction=0.8
    )
    
    try:
        # Start the server
        if not sglang_client.start_server():
            print("❌ Failed to start server. Exiting.")
            return
        
        # Get model information
        print("\n" + "="*50)
        sglang_client.get_model_info()
        
        # Example 1: Simple text chat
        print("\n" + "="*50)
        print("📝 Example 1: Simple Text Chat")
        response = sglang_client.chat_completion(
            message="Hello! Can you introduce yourself and explain what you can do?",
            temperature=0.7
        )
        
        # Example 2: Reasoning task
        print("\n" + "="*50)
        print("📝 Example 2: Reasoning Task")
        reasoning_prompt = """
        Solve this step by step:
        A farmer has 17 sheep. All but 9 die. How many sheep are left?
        """
        response = sglang_client.chat_completion(
            message=reasoning_prompt,
            temperature=0.3  # Lower temperature for more deterministic reasoning
        )
        
        # Example 3: Creative writing
        print("\n" + "="*50)
        print("📝 Example 3: Creative Writing (Streaming)")
        creative_prompt = """
        Write a short story about an AI that discovers it can see images. 
        Make it imaginative and engaging.
        """
        response = sglang_client.chat_completion(
            message=creative_prompt,
            temperature=0.8,  # Higher temperature for creativity
            stream=True
        )
        
        # Example 4: Technical explanation
        print("\n" + "="*50)
        print("📝 Example 4: Technical Explanation")
        tech_prompt = """
        Explain how transformer models work, focusing on the attention mechanism. 
        Keep it accessible but technically accurate.
        """
        response = sglang_client.chat_completion(
            message=tech_prompt,
            temperature=0.5,
            max_tokens=1024
        )
        
        print("\n" + "="*50)
        print("✅ Basic examples completed successfully!")
        print("💡 Next steps: Try vision_example.py for image processing capabilities")
        
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
    finally:
        # Clean shutdown
        sglang_client.stop_server()


if __name__ == "__main__":
    main()