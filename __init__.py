"""
Custom ComfyUI Nodes Optimized for RTX 4090
High-performance nodes with advanced features
"""

from .batch_processor import BatchImageProcessor, BatchLatentProcessor
from .performance_nodes import (
    RTX4090Optimizer,
    MemoryManager,
    GPUMonitor,
    TensorRTAutoConverter
)

NODE_CLASS_MAPPINGS = {
    # Batch Processing
    "BatchImageProcessor": BatchImageProcessor,
    "BatchLatentProcessor": BatchLatentProcessor,

    # Performance
    "RTX4090Optimizer": RTX4090Optimizer,
    "MemoryManager": MemoryManager,
    "GPUMonitor": GPUMonitor,
    "TensorRTAutoConverter": TensorRTAutoConverter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BatchImageProcessor": "Batch Image Processor 🚀",
    "BatchLatentProcessor": "Batch Latent Processor 🚀",
    "RTX4090Optimizer": "RTX 4090 Optimizer ⚡",
    "MemoryManager": "VRAM Manager 💾",
    "GPUMonitor": "GPU Monitor 📊",
    "TensorRTAutoConverter": "TensorRT Auto Converter 🔧",
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']