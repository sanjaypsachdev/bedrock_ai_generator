"""Bedrock AI Generation Package - Video and Text Generation using AWS Bedrock."""

from .video_generator import VideoGenerator
from .text_generator import TextGenerator
from .config import Config
from . import cli

__version__ = "0.1.0"
__all__ = ["VideoGenerator", "TextGenerator", "Config", "cli"]
