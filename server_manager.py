#!/usr/bin/env python3
"""
SGLang Server Manager
====================

A robust server management utility for SGLang that handles:
- Server lifecycle (start/stop/restart)
- Health monitoring
- Configuration management
- Error recovery
- Resource monitoring

This module provides a clean interface for managing SGLang servers
across different examples and use cases.
"""

import os
import sys
import time
import subprocess
import requests
import signal
import psutil
from typing import Optional, Dict, Any, List
import json


class SGLangServerManager:
    """
    Comprehensive server manager for SGLang.
    
    This class handles all aspects of server management including
    startup, shutdown, health monitoring, and configuration.
    """
    
    def __init__(self, 
                 model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                 host: str = "0.0.0.0",
                 port: int = 30000,
                 mem_fraction: float = 0.8,
                 enable_multimodal: bool = True,
                 max_running_requests: int = 200,
                 tp_size: int = 1,
                 custom_args: Optional[Dict[str, Any]] = None):
        """
        Initialize the server manager.
        
        Args:
            model_path: Path to the model (local or HuggingFace)
            host: Server host address
            port: Server port
            mem_fraction: GPU memory fraction to use
            enable_multimodal: Enable multimodal capabilities
            max_running_requests: Maximum concurrent requests
            tp_size: Tensor parallelism size
            custom_args: Additional custom arguments
        """
        self.model_path = model_path
        self.host = host
        self.port = port
        self.mem_fraction = mem_fraction
        self.enable_multimodal = enable_multimodal
        self.max_running_requests = max_running_requests
        self.tp_size = tp_size
        self.custom_args = custom_args or {}
        
        self.server_process = None
        self.base_url = f"http://{host}:{port}/v1"
        self.server_pid = None
        
        # Health monitoring
        self.health_check_interval = 5
        self.max_startup_time = 300
        
    def build_server_command(self) -> List[str]:
        """
        Build the server launch command with all parameters.
        
        Returns:
            List[str]: Complete command as list
        """
        cmd = [
            "python", "-m", "sglang.launch_server",
            "--model-path", self.model_path,
            "--host", self.host,
            "--port", str(self.port),
            "--mem-fraction-static", str(self.mem_fraction),
            "--max-running-requests", str(self.max_running_requests),
        ]
        
        # Add tensor parallelism if > 1
        if self.tp_size > 1:
            cmd.extend(["--tp-size", str(self.tp_size)])
        
        # Add multimodal support if enabled
        if self.enable_multimodal:
            cmd.append("--enable-multimodal")
        
        # Add custom arguments
        for key, value in self.custom_args.items():
            cmd.extend([f"--{key}", str(value)])
        
        return cmd
    
    def start_server(self, timeout: Optional[int] = None) -> bool:
        """
        Start the SGLang server.
        
        Args:
            timeout: Maximum time to wait for startup (None for default)
            
        Returns:
            bool: True if server started successfully, False otherwise
        """
        if self.is_server_running():
            print("⚠️  Server is already running")
            return True
        
        timeout = timeout or self.max_startup_time
        
        print(f"🚀 Starting SGLang server...")
        print(f"   Model: {self.model_path}")
        print(f"   Address: {self.host}:{self.port}")
        print(f"   Memory fraction: {self.mem_fraction}")
        print(f"   Multimodal: {self.enable_multimodal}")
        
        try:
            cmd = self.build_server_command()
            print(f"🔧 Command: {' '.join(cmd)}")
            
            # Start the server process
            self.server_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=os.setsid  # Create new process group
            )
            
            self.server_pid = self.server_process.pid
            print(f"📡 Server process started (PID: {self.server_pid})")
            print("⏳ Waiting for server to initialize...")
            
            # Wait for server to be ready
            if self._wait_for_server_ready(timeout):
                print("✅ Server is ready and responding!")
                return True
            else:
                print("❌ Server failed to start within timeout")
                self._cleanup_failed_start()
                return False
                
        except Exception as e:
            print(f"❌ Failed to start server: {e}")
            self._cleanup_failed_start()
            return False
    
    def _wait_for_server_ready(self, timeout: int) -> bool:
        """
        Wait for the server to become ready by polling health endpoints.
        
        Args:
            timeout: Maximum time to wait (seconds)
            
        Returns:
            bool: True if server becomes ready, False if timeout
        """
        start_time = time.time()
        last_error = None
        
        while time.time() - start_time < timeout:
            # Check if process is still alive
            if self.server_process and self.server_process.poll() is not None:
                print(f"\n❌ Server process died unexpectedly")
                # Try to get error output
                try:
                    stdout, stderr = self.server_process.communicate(timeout=5)
                    if stderr:
                        print(f"Error output: {stderr[-500:]}")  # Last 500 chars
                except:
                    pass
                return False
            
            try:
                # Try to connect to the server
                response = requests.get(f"{self.base_url}/models", timeout=10)
                if response.status_code == 200:
                    # Verify the model is loaded
                    models_data = response.json()
                    if models_data.get("data"):
                        return True
                    else:
                        print(".", end="", flush=True)
                        
            except requests.exceptions.RequestException as e:
                last_error = str(e)
                print(".", end="", flush=True)
            
            time.sleep(self.health_check_interval)
        
        print(f"\n❌ Timeout waiting for server. Last error: {last_error}")
        return False
    
    def _cleanup_failed_start(self):
        """Clean up after a failed server start."""
        if self.server_process:
            try:
                # Kill the process group (includes child processes)
                os.killpg(os.getpgid(self.server_process.pid), signal.SIGTERM)
                self.server_process.wait(timeout=10)
            except:
                try:
                    # Force kill if graceful termination fails
                    os.killpg(os.getpgid(self.server_process.pid), signal.SIGKILL)
                except:
                    pass
            
            self.server_process = None
            self.server_pid = None
    
    def stop_server(self, force: bool = False) -> bool:
        """
        Stop the SGLang server.
        
        Args:
            force: Force kill the server if graceful shutdown fails
            
        Returns:
            bool: True if server stopped successfully, False otherwise
        """
        if not self.server_process:
            print("ℹ️  No server process to stop")
            return True
        
        print("🛑 Stopping SGLang server...")
        
        try:
            if not force:
                # Try graceful shutdown first
                print("   Attempting graceful shutdown...")
                os.killpg(os.getpgid(self.server_process.pid), signal.SIGTERM)
                
                try:
                    self.server_process.wait(timeout=15)
                    print("✅ Server stopped gracefully")
                    self._reset_server_state()
                    return True
                except subprocess.TimeoutExpired:
                    print("⚠️  Graceful shutdown timed out")
            
            # Force kill
            print("   Forcing server shutdown...")
            os.killpg(os.getpgid(self.server_process.pid), signal.SIGKILL)
            self.server_process.wait(timeout=5)
            print("✅ Server force stopped")
            self._reset_server_state()
            return True
            
        except Exception as e:
            print(f"❌ Error stopping server: {e}")
            self._reset_server_state()
            return False
    
    def _reset_server_state(self):
        """Reset internal server state."""
        self.server_process = None
        self.server_pid = None
    
    def restart_server(self, timeout: Optional[int] = None) -> bool:
        """
        Restart the server.
        
        Args:
            timeout: Maximum time to wait for startup
            
        Returns:
            bool: True if restart successful, False otherwise
        """
        print("🔄 Restarting SGLang server...")
        
        if self.is_server_running():
            if not self.stop_server():
                print("❌ Failed to stop server for restart")
                return False
        
        # Wait a moment before restarting
        time.sleep(2)
        
        return self.start_server(timeout)
    
    def is_server_running(self) -> bool:
        """
        Check if the server is running and responsive.
        
        Returns:
            bool: True if server is running and responsive, False otherwise
        """
        # Check if process exists
        if self.server_process and self.server_process.poll() is not None:
            self._reset_server_state()
            return False
        
        # Check if server responds to HTTP requests
        try:
            response = requests.get(f"{self.base_url}/models", timeout=5)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False
    
    def get_server_info(self) -> Optional[Dict[str, Any]]:
        """
        Get server information and status.
        
        Returns:
            Dict with server information, or None if server not running
        """
        if not self.is_server_running():
            return None
        
        try:
            # Get models info
            models_response = requests.get(f"{self.base_url}/models", timeout=10)
            models_data = models_response.json() if models_response.status_code == 200 else {}
            
            # Get basic server info
            info = {
                "status": "running",
                "pid": self.server_pid,
                "host": self.host,
                "port": self.port,
                "base_url": self.base_url,
                "model_path": self.model_path,
                "multimodal_enabled": self.enable_multimodal,
                "models": models_data.get("data", [])
            }
            
            # Add process info if available
            if self.server_pid:
                try:
                    process = psutil.Process(self.server_pid)
                    info.update({
                        "cpu_percent": process.cpu_percent(),
                        "memory_info": process.memory_info()._asdict(),
                        "create_time": process.create_time(),
                        "status": process.status()
                    })
                except psutil.NoSuchProcess:
                    pass
            
            return info
            
        except Exception as e:
            print(f"❌ Error getting server info: {e}")
            return None
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a comprehensive health check.
        
        Returns:
            Dict with health check results
        """
        health = {
            "server_running": False,
            "http_responsive": False,
            "models_loaded": False,
            "timestamp": time.time(),
            "errors": []
        }
        
        try:
            # Check if server process exists
            if self.server_process and self.server_process.poll() is None:
                health["server_running"] = True
            else:
                health["errors"].append("Server process not running")
            
            # Check HTTP responsiveness
            try:
                response = requests.get(f"{self.base_url}/models", timeout=10)
                if response.status_code == 200:
                    health["http_responsive"] = True
                    
                    # Check if models are loaded
                    models_data = response.json()
                    if models_data.get("data"):
                        health["models_loaded"] = True
                        health["loaded_models"] = [
                            model.get("id", "unknown") for model in models_data["data"]
                        ]
                    else:
                        health["errors"].append("No models loaded")
                else:
                    health["errors"].append(f"HTTP error: {response.status_code}")
                    
            except requests.exceptions.RequestException as e:
                health["errors"].append(f"HTTP request failed: {e}")
            
            # Overall health status
            health["healthy"] = (
                health["server_running"] and 
                health["http_responsive"] and 
                health["models_loaded"]
            )
            
        except Exception as e:
            health["errors"].append(f"Health check error: {e}")
        
        return health
    
    def __enter__(self):
        """Context manager entry."""
        if not self.start_server():
            raise RuntimeError("Failed to start SGLang server")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures server is stopped."""
        self.stop_server()


def main():
    """
    Example usage of the SGLang Server Manager.
    """
    print("🔧 SGLang Server Manager Example")
    print("=" * 40)
    
    # Create server manager
    server_manager = SGLangServerManager(
        model_path="Qwen/Qwen2.5-VL-7B-Instruct",
        port=30000,
        mem_fraction=0.8,
        enable_multimodal=True
    )
    
    try:
        # Example 1: Basic server management
        print("\n📋 Example 1: Basic Server Management")
        
        if server_manager.start_server():
            print("✅ Server started successfully")
            
            # Get server info
            info = server_manager.get_server_info()
            if info:
                print(f"📊 Server Info:")
                print(f"   Status: {info['status']}")
                print(f"   PID: {info['pid']}")
                print(f"   Models: {len(info['models'])}")
            
            # Health check
            health = server_manager.health_check()
            print(f"🏥 Health Check:")
            print(f"   Healthy: {health['healthy']}")
            print(f"   HTTP Responsive: {health['http_responsive']}")
            print(f"   Models Loaded: {health['models_loaded']}")
            
            # Stop server
            server_manager.stop_server()
        
        # Example 2: Context manager usage
        print("\n📋 Example 2: Context Manager Usage")
        
        with server_manager as sm:
            print("✅ Server started via context manager")
            info = sm.get_server_info()
            print(f"📊 Model loaded: {info['models'][0]['id'] if info and info['models'] else 'None'}")
        
        print("✅ Server automatically stopped")
        
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        # Ensure cleanup
        if server_manager.is_server_running():
            server_manager.stop_server()


if __name__ == "__main__":
    main()