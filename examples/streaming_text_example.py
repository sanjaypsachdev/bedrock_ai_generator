"""Example of streaming text generation using the bedrock_ai package."""

import sys
import os

# Add the parent directory to the path so we can import bedrock_ai
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bedrock_ai import TextGenerator, Config


def example_basic_streaming():
    """Example of basic streaming text generation."""
    print("=== Basic Streaming Text Generation ===")
    
    config = Config()
    text_generator = TextGenerator(config)
    
    prompt = "Write a short story about a magical library"
    
    try:
        # Use the streaming display method
        generated_text = text_generator.generate_text_stream_with_display(
            prompt=prompt,
            max_tokens=300,
            temperature=0.8,
            delay=0.03  # Faster streaming for demo
        )
        
        print(f"\n📝 Complete generated text length: {len(generated_text)} characters")
        
    except Exception as e:
        print(f"Error: {e}")


def example_streaming_with_system_prompt():
    """Example of streaming with system prompt."""
    print("\n=== Streaming with System Prompt ===")
    
    config = Config()
    text_generator = TextGenerator(config)
    
    system_prompt = "You are a helpful coding assistant. Provide clear, concise explanations."
    prompt = "Explain what a Python decorator is and show a simple example"
    
    try:
        generated_text = text_generator.generate_text_stream_with_display(
            prompt=prompt,
            max_tokens=400,
            temperature=0.3,  # Lower temperature for technical content
            system_prompt=system_prompt,
            delay=0.02
        )
        
        print(f"\n📝 Complete generated text length: {len(generated_text)} characters")
        
    except Exception as e:
        print(f"Error: {e}")


def example_raw_streaming():
    """Example of using raw streaming generator."""
    print("\n=== Raw Streaming Generator ===")
    
    config = Config()
    text_generator = TextGenerator(config)
    
    prompt = "List 5 benefits of renewable energy"
    
    try:
        print(f"🔄 Generating text for: '{prompt}'")
        print("Raw streaming chunks:")
        print("-" * 50)
        
        full_text = ""
        chunk_count = 0
        
        for chunk in text_generator.generate_text_stream(
            prompt=prompt,
            max_tokens=200,
            temperature=0.5
        ):
            chunk_count += 1
            full_text += chunk
            print(f"Chunk {chunk_count}: '{chunk}'")
        
        print("-" * 50)
        print(f"✅ Streaming complete! Total chunks: {chunk_count}")
        print(f"📝 Full text:\n{full_text}")
        
    except Exception as e:
        print(f"⚠️  Streaming failed, error: {e}")
        print("This might happen if the model doesn't support streaming.")


def main():
    """Run all streaming text generation examples."""
    try:
        example_basic_streaming()
        example_streaming_with_system_prompt()
        example_raw_streaming()
        
        print("\n" + "="*60)
        print("🎉 All streaming examples completed!")
        print("\n💡 Tips:")
        print("- Streaming works best with models that support it (like Claude)")
        print("- If streaming fails, the system falls back to regular generation")
        print("- Adjust the delay parameter to control streaming speed")
        print("- Use lower temperature for more focused, technical content")
        
        return 0
        
    except Exception as e:
        print(f"Error running examples: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
