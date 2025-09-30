"""Configuration module for AWS clients and settings."""

import os
import boto3
from dotenv import load_dotenv


class Config:
    """Configuration class for managing AWS clients and environment variables."""
    
    def __init__(self):
        """Initialize configuration by loading environment variables."""
        load_dotenv()
        self._region = 'us-east-1'
        self._video_model_id = os.getenv('VIDEO_GEN_MODEL_ID')
        self._text_model_id = os.getenv('TEXT_GEN_MODEL_ID')
        
        # Initialize AWS clients
        self._bedrock_runtime = None
        self._bedrock = None
        self._s3 = None
    
    @property
    def region(self) -> str:
        """Get AWS region."""
        return self._region
    
    @property
    def video_model_id(self) -> str:
        """Get video generation model ID."""
        if not self._video_model_id:
            raise ValueError("VIDEO_GEN_MODEL_ID environment variable is not set")
        return self._video_model_id
    
    @property
    def text_model_id(self) -> str:
        """Get text generation model ID."""
        if not self._text_model_id:
            # Default to Claude 3.5 Sonnet if not specified
            return "anthropic.claude-3-5-sonnet-20241022-v2:0"
        return self._text_model_id
    
    @property
    def bedrock_runtime(self):
        """Get Bedrock Runtime client (lazy initialization)."""
        if self._bedrock_runtime is None:
            self._bedrock_runtime = boto3.client('bedrock-runtime', region_name=self._region)
        return self._bedrock_runtime
    
    @property
    def bedrock(self):
        """Get Bedrock client (lazy initialization)."""
        if self._bedrock is None:
            self._bedrock = boto3.client('bedrock', region_name=self._region)
        return self._bedrock
    
    @property
    def s3(self):
        """Get S3 client (lazy initialization)."""
        if self._s3 is None:
            self._s3 = boto3.client('s3')
        return self._s3
