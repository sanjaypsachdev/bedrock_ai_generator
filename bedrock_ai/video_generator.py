"""Video generation module using AWS Bedrock."""

import random
from typing import Dict, Any, Optional
from .config import Config


class VideoGenerator:
    """Video generator using AWS Bedrock."""
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize VideoGenerator.
        
        Args:
            config: Configuration instance. If None, creates a new one.
        """
        self.config = config or Config()
    
    def generate_video(
        self,
        prompt: str,
        s3_output_uri: str,
        fps: int = 24,
        duration_seconds: int = 6,
        dimension: str = "1280x720",
        seed: Optional[int] = None
    ) -> str:
        """
        Generate a video from text prompt using AWS Bedrock.
        
        Args:
            prompt: Text prompt for video generation
            s3_output_uri: S3 URI where the generated video will be stored
            fps: Frames per second (default: 24)
            duration_seconds: Video duration in seconds (default: 6)
            dimension: Video dimensions (default: "1280x720")
            seed: Random seed for reproducible results. If None, generates random seed.
            
        Returns:
            str: Invocation ARN of the async job
            
        Raises:
            ValueError: If required parameters are missing or invalid
        """
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        
        if not s3_output_uri.startswith("s3://"):
            raise ValueError("S3 output URI must start with 's3://'")
        
        # Generate random seed if not provided
        if seed is None:
            seed = random.randint(0, 2147483646)
        
        model_input = {
            "taskType": "TEXT_VIDEO",
            "textToVideoParams": {"text": prompt},
            "videoGenerationConfig": {
                "fps": fps,
                "durationSeconds": duration_seconds,
                "dimension": dimension,
                "seed": seed,
            },
        }
        
        output_config = {
            "s3OutputDataConfig": {
                "s3Uri": s3_output_uri
            }
        }
        
        try:
            response = self.config.bedrock_runtime.start_async_invoke(
                modelId=self.config.video_model_id,
                modelInput=model_input,
                outputDataConfig=output_config
            )
            
            invocation_arn = response['invocationArn']
            print(f"Video generation job submitted successfully. Invocation ARN: {invocation_arn}")
            return invocation_arn
            
        except Exception as e:
            raise RuntimeError(f"Failed to start video generation: {str(e)}") from e
    
    def get_job_status(self, invocation_arn: str) -> Dict[str, Any]:
        """
        Get the status of a video generation job.
        
        Args:
            invocation_arn: The invocation ARN returned from generate_video
            
        Returns:
            Dict containing job status information
        """
        try:
            response = self.config.bedrock_runtime.get_async_invoke(
                invocationArn=invocation_arn
            )
            return response
        except Exception as e:
            raise RuntimeError(f"Failed to get job status: {str(e)}") from e
