#!/usr/bin/env python3
"""
Basic SGLang Example with Qwen2.5-VL - Learning Guide
=====================================================

🎓 LEARNING OBJECTIVES:
After completing this example, you will understand:
1. How SGLang works as a serving framework for large language models
2. The difference between SGLang and direct model inference
3. How to set up and manage SGLang servers
4. OpenAI-compatible API usage with SGLang
5. Best practices for error handling and resource management

🔍 WHAT IS SGLang?
SGLang (Structured Generation Language) is a fast serving framework for large language models 
and vision-language models. It provides:
- High-performance inference with optimizations like RadixAttention and continuous batching
- OpenAI-compatible APIs for easy integration
- Support for structured outputs, function calling, and multimodal models
- Efficient memory management and GPU utilization

🏗️ ARCHITECTURE OVERVIEW:
SGLang follows a client-server architecture:
1. SERVER: Hosts the model and handles inference requests
2. CLIENT: Sends requests to the server via HTTP API (OpenAI-compatible)
3. This separation allows multiple clients to share the same model efficiently

Prerequisites:
- SGLang installed: pip install sglang[all]
- Qwen2.5-VL model available locally or via HuggingFace
- Sufficient GPU memory (recommended: 8GB+ for 7B model)
- Basic understanding of Python and HTTP APIs
"""

# ================================================================================================
# IMPORTS AND DEPENDENCIES
# ================================================================================================

import os          # For environment variables and file operations
import sys         # For system-specific parameters and functions
import time        # For timing operations and delays
import subprocess  # For launching the SGLang server process
import requests    # For HTTP requests to check server health
import signal      # For handling graceful shutdown (Ctrl+C)
from typing import Optional  # For type hints

# 📚 LEARNING NOTE: OpenAI Client
# We use the OpenAI Python client to communicate with SGLang because SGLang provides
# OpenAI-compatible APIs. This means you can use familiar OpenAI patterns!
from openai import OpenAI


class SGLangBasicClient:
    """
    🎓 LEARNING: SGLang Client Wrapper Class
    
    This wrapper class demonstrates fundamental SGLang patterns:
    1. Server lifecycle management (start/stop)
    2. Health checking and monitoring
    3. OpenAI-compatible API usage
    4. Error handling and resource cleanup
    
    🔍 WHY USE A WRAPPER?
    - Abstracts SGLang server management complexity
    - Provides consistent error handling
    - Ensures proper resource cleanup
    - Makes code more maintainable and reusable
    
    🏗️ DESIGN PATTERN:
    This follows the "Manager" pattern where one class handles the complete
    lifecycle of a resource (SGLang server in this case).
    """
    
    def __init__(self, 
                 model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                 host: str = "0.0.0.0", 
                 port: int = 30000,
                 mem_fraction: float = 0.8):
        """
        🎓 LEARNING: SGLang Client Initialization
        
        Args:
            model_path: Path to the model (local path or HuggingFace model ID)
                       📚 Can be: "/path/to/local/model" or "Qwen/Qwen2.5-VL-7B-Instruct"
            host: Server host address (0.0.0.0 = accept connections from any IP)
                  📚 Use "127.0.0.1" for localhost-only access
            port: Server port (choose unused port, typically 30000-30099)
                  📚 SGLang convention: use ports in 30000+ range
            mem_fraction: GPU memory fraction (0.8 = use 80% of GPU memory)
                         📚 Lower this if you get OOM errors or need memory for other processes
        
        💡 BEST PRACTICES:
        - Start with mem_fraction=0.8 and adjust based on your GPU
        - Use descriptive model paths for clarity
        - Choose ports that don't conflict with other services
        """
        # 📚 LEARNING: Instance Variables
        self.model_path = model_path     # Model to load (local path or HuggingFace ID)
        self.host = host                 # Server host address
        self.port = port                 # Server port number
        self.mem_fraction = mem_fraction # GPU memory fraction to use
        
        # 🔧 SERVER MANAGEMENT
        self.server_process = None       # Will hold the subprocess running SGLang server
        self.client = None              # Will hold the OpenAI client instance
        
        # 🌐 API ENDPOINT
        # SGLang provides OpenAI-compatible APIs at /v1 endpoint
        self.base_url = f"http://{host}:{port}/v1"
        
        # 💡 LEARNING TIP: The /v1 path is OpenAI's API versioning convention
        # SGLang follows this standard for compatibility
        
    def start_server(self, timeout: int = 300) -> bool:
        """
        🎓 LEARNING: SGLang Server Startup Process
        
        This method demonstrates the complete SGLang server startup workflow:
        1. Build the server command with appropriate arguments
        2. Launch the server as a subprocess
        3. Wait for the server to become ready (health checking)
        4. Initialize the OpenAI client for API communication
        
        Args:
            timeout: Maximum time to wait for server startup (seconds)
                    📚 Large models can take 60-300 seconds to load
            
        Returns:
            bool: True if server started successfully, False otherwise
            
        🔍 WHY THIS APPROACH?
        - Subprocess allows independent server lifecycle management
        - Health checking ensures server is actually ready before use
        - Timeout prevents infinite waiting on startup failures
        """
        print(f"🚀 Starting SGLang server with model: {self.model_path}")
        
        # 🔧 LEARNING: SGLang Server Command Construction
        # SGLang server is launched via Python module: python -m sglang.launch_server
        cmd = [
            "python", "-m", "sglang.launch_server",  # Launch SGLang server module
            
            # 📚 MODEL CONFIGURATION
            "--model-path", self.model_path,          # Which model to load
            
            # 🌐 NETWORK CONFIGURATION  
            "--host", self.host,                      # Server host (0.0.0.0 = all interfaces)
            "--port", str(self.port),                 # Server port
            
            # 💾 MEMORY CONFIGURATION
            "--mem-fraction-static", str(self.mem_fraction),  # GPU memory allocation
            
            # 🖼️ MULTIMODAL SUPPORT
            "--enable-multimodal",  # 🚨 CRITICAL for vision-language models like Qwen2.5-VL
        ]
        
        # 💡 LEARNING NOTE: --enable-multimodal
        # This flag is ESSENTIAL for vision-language models. Without it, the model
        # won't be able to process images, only text!
        
        try:
            # 🚀 LEARNING: Subprocess Management
            # We use subprocess.Popen to start SGLang server as a separate process
            self.server_process = subprocess.Popen(
                cmd,                           # Command to execute
                stdout=subprocess.PIPE,        # Capture standard output
                stderr=subprocess.PIPE,        # Capture error output  
                text=True                      # Handle output as text (not bytes)
            )
            
            # 💡 WHY SUBPROCESS?
            # - Allows independent lifecycle management
            # - Can capture and monitor server output
            # - Easy to terminate when needed
            # - Isolates server from client process
            
            print(f"📡 Server starting on {self.host}:{self.port}...")
            print("⏳ Waiting for server to initialize...")
            
            # 🔍 LEARNING: Health Checking
            # We must wait for the server to be ready before using it
            # Large models can take minutes to load!
            if self._wait_for_server(timeout):
                print("✅ Server is ready!")
                
                # 🌐 LEARNING: OpenAI Client Initialization
                # SGLang provides OpenAI-compatible APIs, so we use the OpenAI client
                self.client = OpenAI(
                    base_url=self.base_url,    # Point to our SGLang server
                    api_key="EMPTY"            # SGLang doesn't require real API keys
                )
                
                # 💡 WHY "EMPTY" API KEY?
                # SGLang is self-hosted, so no real API key needed
                # But OpenAI client requires some value, so we use "EMPTY"
                
                return True
            else:
                print("❌ Server failed to start within timeout")
                self.stop_server()  # Clean up failed startup
                return False
                
        except Exception as e:
            print(f"❌ Failed to start server: {e}")
            return False
    
    def _wait_for_server(self, timeout: int) -> bool:
        """
        🎓 LEARNING: Server Health Checking
        
        This method demonstrates how to properly wait for SGLang server startup:
        1. Poll the /models endpoint until it responds successfully
        2. Verify the model is actually loaded (not just server started)
        3. Handle network errors gracefully during startup
        4. Respect timeout to avoid infinite waiting
        
        Args:
            timeout: Maximum time to wait (seconds)
            
        Returns:
            bool: True if server becomes ready, False if timeout
            
        🔍 WHY HEALTH CHECKING?
        - Server process starting ≠ server ready to serve requests
        - Model loading can take significant time
        - Network services need time to bind to ports
        - Prevents client errors from premature requests
        """
        start_time = time.time()
        
        # 🔄 LEARNING: Polling Loop Pattern
        # Keep checking until server is ready or timeout is reached
        while time.time() - start_time < timeout:
            try:
                # 🌐 HEALTH CHECK: Try to get models list
                # The /models endpoint tells us if SGLang is ready and what models are loaded
                response = requests.get(f"{self.base_url}/models", timeout=5)
                
                if response.status_code == 200:
                    # 💡 200 OK means server is ready and responding!
                    return True
                    
            except requests.exceptions.RequestException:
                # 🔧 EXPECTED: Connection errors during startup are normal
                # The server might not be listening yet, or still loading the model
                pass
            
            # ⏱️ POLLING STRATEGY
            time.sleep(2)                    # Wait 2 seconds between checks
            print(".", end="", flush=True)   # Show progress dots
            
        # 💡 LEARNING TIP: Why polling?
        # - Simple and reliable way to check service availability
        # - Handles various startup failure modes gracefully
        # - Provides user feedback during long operations
        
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
        🎓 LEARNING: Chat Completion with SGLang
        
        This method demonstrates the core SGLang usage pattern:
        1. Format the request using OpenAI's chat completion format
        2. Send the request to SGLang server
        3. Handle both streaming and non-streaming responses
        4. Process the response appropriately
        
        Args:
            message: User message/prompt
                    📚 This is what you want the AI to respond to
            temperature: Sampling temperature (0.0-2.0)
                        📚 0.0 = deterministic, 1.0 = balanced, 2.0 = very creative
            max_tokens: Maximum tokens to generate
                       📚 Roughly 1 token = 0.75 words in English
            stream: Whether to stream the response
                   📚 True = get response incrementally, False = wait for complete response
            
        Returns:
            str: Model response, or None if error
            
        🔍 PARAMETER GUIDE:
        - temperature: Controls randomness
          • 0.0-0.3: Focused, deterministic (good for facts, code)
          • 0.4-0.8: Balanced creativity
          • 0.9-2.0: Very creative (good for stories, brainstorming)
        - max_tokens: Limits response length (important for cost control)
        """
        if not self.client:
            print("❌ Client not initialized. Start server first.")
            return None
        
        try:
            print(f"💬 Sending message: {message[:100]}...")
            
            # 🌐 LEARNING: OpenAI Chat Completion Format
            # SGLang uses the same format as OpenAI for consistency
            response = self.client.chat.completions.create(
                model=self.model_path,        # Which model to use (must match server)
                
                # 💬 CHAT FORMAT
                # Messages is a list of conversation turns
                messages=[{"role": "user", "content": message}],
                
                # 🎛️ GENERATION PARAMETERS
                temperature=temperature,       # Controls randomness
                max_tokens=max_tokens,        # Limits response length
                stream=stream                 # Streaming vs batch response
            )
            
            # 💡 LEARNING: Chat Messages Format
            # Each message has: {"role": "user|assistant|system", "content": "text"}
            # - "system": Sets AI behavior/personality
            # - "user": User inputs
            # - "assistant": AI responses (for conversation history)
            
            # 🔄 LEARNING: Response Handling
            if stream:
                # 🌊 STREAMING MODE
                # Response comes in chunks as the model generates text
                print("📝 Streaming response:")
                full_response = ""
                
                for chunk in response:
                    # Each chunk contains a delta (incremental content)
                    if chunk.choices[0].delta.content:
                        content = chunk.choices[0].delta.content
                        print(content, end="", flush=True)  # Print immediately
                        full_response += content            # Build complete response
                        
                print()  # New line after streaming
                return full_response
                
            else:
                # 📦 BATCH MODE
                # Wait for complete response, then return it all at once
                result = response.choices[0].message.content
                print(f"📝 Response: {result}")
                return result
                
            # 💡 WHEN TO USE STREAMING?
            # - Streaming: Better user experience, see response as it's generated
            # - Batch: Simpler to handle, better for programmatic processing
                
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