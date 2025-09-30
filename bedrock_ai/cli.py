"""Command-line interface for the Bedrock AI generators."""

import argparse
import sys
from typing import Optional

from .video_generator import VideoGenerator
from .text_generator import TextGenerator
from .config import Config


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser."""
    parser = argparse.ArgumentParser(
        description="Generate videos and text using AWS Bedrock",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    # Add subcommands
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Video generation subcommand
    video_parser = subparsers.add_parser("video", help="Generate videos")
    video_parser.add_argument(
        "prompt",
        help="Text prompt for video generation"
    )
    video_parser.add_argument(
        "s3_output_uri",
        help="S3 URI where the generated video will be stored (e.g., s3://bucket/path/)"
    )
    video_parser.add_argument(
        "--fps",
        type=int,
        default=24,
        help="Frames per second (default: 24)"
    )
    video_parser.add_argument(
        "--duration",
        type=int,
        default=6,
        help="Video duration in seconds (default: 6)"
    )
    video_parser.add_argument(
        "--dimension",
        default="1280x720",
        help="Video dimensions (default: 1280x720)"
    )
    video_parser.add_argument(
        "--seed",
        type=int,
        help="Random seed for reproducible results (optional)"
    )
    video_parser.add_argument(
        "--check-status",
        help="Check the status of a video generation job using invocation ARN"
    )
    
    # Text generation subcommand
    text_parser = subparsers.add_parser("text", help="Generate text")
    text_parser.add_argument(
        "prompt",
        help="Text prompt for text generation"
    )
    text_parser.add_argument(
        "--max-tokens",
        type=int,
        default=1000,
        help="Maximum number of tokens to generate (default: 1000)"
    )
    text_parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Controls randomness (0.0-1.0, default: 0.7)"
    )
    text_parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Controls diversity via nucleus sampling (default: 0.9)"
    )
    text_parser.add_argument(
        "--system-prompt",
        help="Optional system prompt to set context"
    )
    text_parser.add_argument(
        "--output-file",
        help="Optional file to save the generated text"
    )
    
    # Streaming text generation subcommand
    stream_parser = subparsers.add_parser("stream", help="Generate text with streaming")
    stream_parser.add_argument(
        "prompt",
        help="Text prompt for streaming text generation"
    )
    stream_parser.add_argument(
        "--max-tokens",
        type=int,
        default=1000,
        help="Maximum number of tokens to generate (default: 1000)"
    )
    stream_parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Controls randomness (0.0-1.0, default: 0.7)"
    )
    stream_parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Controls diversity via nucleus sampling (default: 0.9)"
    )
    stream_parser.add_argument(
        "--system-prompt",
        help="Optional system prompt to set context"
    )
    stream_parser.add_argument(
        "--delay",
        type=float,
        default=0.05,
        help="Delay between character display in seconds (default: 0.05)"
    )
    stream_parser.add_argument(
        "--output-file",
        help="Optional file to save the generated text"
    )
    
    return parser


def main(args: Optional[list] = None) -> int:
    """Main CLI entry point."""
    parser = create_parser()
    parsed_args = parser.parse_args(args)
    
    if not parsed_args.command:
        parser.print_help()
        return 1
    
    try:
        config = Config()
        
        if parsed_args.command == "video":
            return handle_video_command(config, parsed_args)
        elif parsed_args.command == "text":
            return handle_text_command(config, parsed_args)
        elif parsed_args.command == "stream":
            return handle_stream_command(config, parsed_args)
        else:
            print(f"Unknown command: {parsed_args.command}", file=sys.stderr)
            return 1
            
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def handle_video_command(config: Config, args) -> int:
    """Handle video generation command."""
    video_generator = VideoGenerator(config)
    
    if args.check_status:
        # Check job status
        status = video_generator.get_job_status(args.check_status)
        print(f"Job Status: {status.get('status', 'Unknown')}")
        if 'outputDataConfig' in status:
            print(f"Output Location: {status['outputDataConfig']}")
        return 0
    
    # Generate video
    invocation_arn = video_generator.generate_video(
        prompt=args.prompt,
        s3_output_uri=args.s3_output_uri,
        fps=args.fps,
        duration_seconds=args.duration,
        dimension=args.dimension,
        seed=args.seed
    )
    
    print(f"Video generation started successfully!")
    print(f"Invocation ARN: {invocation_arn}")
    print(f"Use 'bedrock-ai-cli video --check-status {invocation_arn}' to check the job status")
    
    return 0


def handle_text_command(config: Config, args) -> int:
    """Handle text generation command."""
    text_generator = TextGenerator(config)
    
    # Generate text
    generated_text = text_generator.generate_text(
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        system_prompt=args.system_prompt
    )
    
    print(f"Generated text:")
    print("-" * 50)
    print(generated_text)
    print("-" * 50)
    
    # Save to file if requested
    if args.output_file:
        try:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                f.write(generated_text)
            print(f"Text saved to: {args.output_file}")
        except Exception as e:
            print(f"Warning: Could not save to file: {e}", file=sys.stderr)
    
    return 0


def handle_stream_command(config: Config, args) -> int:
    """Handle streaming text generation command."""
    text_generator = TextGenerator(config)
    
    # Generate streaming text
    generated_text = text_generator.generate_text_stream_with_display(
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        system_prompt=args.system_prompt,
        delay=args.delay
    )
    
    # Save to file if requested
    if args.output_file:
        try:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                f.write(generated_text)
            print(f"\n💾 Text saved to: {args.output_file}")
        except Exception as e:
            print(f"Warning: Could not save to file: {e}", file=sys.stderr)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
