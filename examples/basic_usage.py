"""Example of basic usage of the bedrock_ai package."""

import sys
import os

# Add the parent directory to the path so we can import bedrock_ai
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bedrock_ai import VideoGenerator, TextGenerator, Config


def main():
    """Demonstrate basic usage of the video and text generators."""
    try:
        # Initialize configuration
        config = Config()
        
        # === VIDEO GENERATION EXAMPLES ===
        print("=== VIDEO GENERATION ===")
        
        # Create video generator
        video_generator = VideoGenerator(config)
        
        # Example 1: Basic video generation
        print("Generating video with basic settings...")
        invocation_arn = video_generator.generate_video(
            prompt="A cat playing with a ball of yarn",
            s3_output_uri="s3://your-bucket/videos/"
        )
        print(f"Job started with ARN: {invocation_arn}")
        
        # Example 2: Custom settings
        print("\nGenerating video with custom settings...")
        invocation_arn2 = video_generator.generate_video(
            prompt="A sunset over mountains",
            s3_output_uri="s3://your-bucket/videos/",
            fps=30,
            duration_seconds=10,
            dimension="1920x1080",
            seed=12345
        )
        print(f"Job started with ARN: {invocation_arn2}")
        
        # === TEXT GENERATION EXAMPLES ===
        print("\n" + "="*50)
        print("=== TEXT GENERATION ===")
        
        # Create text generator
        text_generator = TextGenerator(config)
        
        # Example 3: Basic text generation
        print("\nGenerating text with basic settings...")
        generated_text = text_generator.generate_text(
            prompt="Write a short poem about the ocean",
            max_tokens=200
        )
        print(f"Generated text:\n{generated_text}")
        
        # Example 4: Text generation with custom settings
        print("\nGenerating text with custom settings...")
        generated_text2 = text_generator.generate_text(
            prompt="Explain quantum computing in simple terms",
            max_tokens=300,
            temperature=0.3,  # Lower temperature for more focused output
            top_p=0.8,
            system_prompt="You are a helpful science teacher explaining complex topics simply."
        )
        print(f"Generated explanation:\n{generated_text2}")
        
        # Example 5: Check job status (uncomment to use)
        # print("\nChecking video job status...")
        # status = video_generator.get_job_status(invocation_arn)
        # print(f"Status: {status}")
        
        print("\n" + "="*50)
        print("All examples completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
