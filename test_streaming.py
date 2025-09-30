#!/usr/bin/env python3
"""Test script to verify streaming text generation."""

from bedrock_ai import TextGenerator, Config

def test_streaming():
    """Test streaming text generation."""
    try:
        config = Config()
        print(f"Using text model: {config.text_model_id}")
        
        text_generator = TextGenerator(config)
        
        # Test streaming text generation
        print("Testing streaming text generation...")
        result = text_generator.generate_text_stream_with_display(
            prompt="Write a short poem about coding",
            max_tokens=100,
            temperature=0.7,
            delay=0.01  # Faster for testing
        )
        
        print("\n✅ Streaming text generation successful!")
        return True
        
    except Exception as e:
        print(f"❌ Streaming text generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_streaming()
    exit(0 if success else 1)
