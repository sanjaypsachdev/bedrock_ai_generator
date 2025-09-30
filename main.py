"""Main entry point for the Bedrock AI generation application."""

from bedrock_ai import VideoGenerator, TextGenerator, Config


def generate_video(prompt):
    """Generate a video based on the prompt using Bedrock."""
    # Configuration
    s3_output_uri = "s3://gen-ai-exercise-sanjaypsachdev/video/"
    
    # Initialize configuration and video generator
    config = Config()
    video_generator = VideoGenerator(config)
    
    # Generate video
    invocation_arn = video_generator.generate_video(
        prompt=prompt,
        s3_output_uri=s3_output_uri,
        fps=24,
        duration_seconds=6,
        dimension="1280x720"
    )
    
    print(f"Video generation started successfully!")
    print(f"You can check the job status using the invocation ARN: {invocation_arn}")
    
    return invocation_arn


def generate_text(prompt):
    """Generate text based on the prompt using Bedrock."""
    # Initialize configuration and text generator
    config = Config()
    text_generator = TextGenerator(config)
    
    # Generate text
    generated_text = text_generator.generate_text(
        prompt=prompt,
        max_tokens=500,
        temperature=0.7,
        top_p=0.9
    )
    
    print(f"Generated text:")
    print("-" * 50)
    print(generated_text)
    print("-" * 50)
    
    return generated_text


def display_menu():
    """Display the main menu options."""
    print("\n" + "="*60)
    print("🤖 AWS Bedrock AI Generator")
    print("="*60)
    print("Choose an option:")
    print("1. 🎥 Generate Video")
    print("2. 📝 Generate Text")
    print("3. ✨ Generate Text (Streaming)")
    print("4. ❌ Quit")
    print("-" * 60)


def get_user_choice():
    """Get and validate user choice."""
    while True:
        try:
            choice = input("Enter your choice (1-4): ").strip()
            if choice in ['1', '2', '3', '4']:
                return int(choice)
            else:
                print("❌ Invalid choice. Please enter 1, 2, 3, or 4.")
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            return 4
        except Exception:
            print("❌ Invalid input. Please enter 1, 2, 3, or 4.")


def handle_video_generation():
    """Handle video generation workflow."""
    print("\n🎥 === Video Generation ===")
    
    # Get prompt from user
    prompt = input("Enter your video prompt: ").strip()
    if not prompt:
        print("❌ Prompt cannot be empty.")
        return
    
    try:
        print(f"\n🔄 Generating video for: '{prompt}'")
        invocation_arn = generate_video(prompt)
        print(f"✅ Video generation request submitted successfully!")
        
    except Exception as e:
        print(f"❌ Error generating video: {e}")


def handle_text_generation():
    """Handle text generation workflow."""
    print("\n📝 === Text Generation ===")
    
    # Get prompt from user
    prompt = input("Enter your text prompt: ").strip()
    if not prompt:
        print("❌ Prompt cannot be empty.")
        return
    
    # Ask for optional parameters
    print("\n⚙️  Optional settings (press Enter for defaults):")
    
    try:
        max_tokens_input = input("Max tokens (default: 500): ").strip()
        max_tokens = int(max_tokens_input) if max_tokens_input else 500
        
        temp_input = input("Temperature 0.0-1.0 (default: 0.7): ").strip()
        temperature = float(temp_input) if temp_input else 0.7
        
        system_prompt = input("System prompt (optional): ").strip()
        system_prompt = system_prompt if system_prompt else None
        
    except ValueError:
        print("⚠️  Invalid input for settings, using defaults.")
        max_tokens = 500
        temperature = 0.7
        system_prompt = None
    
    try:
        print(f"\n🔄 Generating text for: '{prompt}'")
        
        # Initialize configuration and text generator
        config = Config()
        text_generator = TextGenerator(config)
        
        # Generate text with custom parameters
        generated_text = text_generator.generate_text(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
            system_prompt=system_prompt
        )
        
        print(f"\n✅ Generated text:")
        print("-" * 50)
        print(generated_text)
        print("-" * 50)
        
    except Exception as e:
        print(f"❌ Error generating text: {e}")


def handle_streaming_text_generation():
    """Handle streaming text generation workflow."""
    print("\n✨ === Streaming Text Generation ===")
    
    # Get prompt from user
    prompt = input("Enter your text prompt: ").strip()
    if not prompt:
        print("❌ Prompt cannot be empty.")
        return
    
    # Ask for optional parameters
    print("\n⚙️  Optional settings (press Enter for defaults):")
    
    try:
        max_tokens_input = input("Max tokens (default: 500): ").strip()
        max_tokens = int(max_tokens_input) if max_tokens_input else 500
        
        temp_input = input("Temperature 0.0-1.0 (default: 0.7): ").strip()
        temperature = float(temp_input) if temp_input else 0.7
        
        delay_input = input("Streaming delay in seconds (default: 0.05): ").strip()
        delay = float(delay_input) if delay_input else 0.05
        
        system_prompt = input("System prompt (optional): ").strip()
        system_prompt = system_prompt if system_prompt else None
        
    except ValueError:
        print("⚠️  Invalid input for settings, using defaults.")
        max_tokens = 500
        temperature = 0.7
        delay = 0.05
        system_prompt = None
    
    try:
        # Initialize configuration and text generator
        config = Config()
        text_generator = TextGenerator(config)
        
        # Generate streaming text
        generated_text = text_generator.generate_text_stream_with_display(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
            system_prompt=system_prompt,
            delay=delay
        )
        
    except Exception as e:
        print(f"❌ Error generating streaming text: {e}")


def main():
    """Main function with interactive menu."""
    print("🚀 Welcome to AWS Bedrock AI Generator!")
    
    while True:
        try:
            display_menu()
            choice = get_user_choice()
            
            if choice == 1:
                handle_video_generation()
            elif choice == 2:
                handle_text_generation()
            elif choice == 3:
                handle_streaming_text_generation()
            elif choice == 4:
                print("\n👋 Thank you for using AWS Bedrock AI Generator!")
                return 0
                
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            return 0
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            print("🔄 Returning to main menu...")
            continue


if __name__ == "__main__":
    main()
