#!/usr/bin/env python3
"""Test script to verify the text generation fix."""

from bedrock_ai import TextGenerator, Config

def test_text_generation():
    """Test basic text generation."""
    try:
        config = Config()
        print(f"Using text model: {config.text_model_id}")
        
        text_generator = TextGenerator(config)
        
        # Test basic text generation
        result = text_generator.generate_text(
            prompt="Hello, how are you?",
            max_tokens=50,
            temperature=0.7
        )
        
        print("✅ Text generation successful!")
        print(f"Result: {result}")
        return True
        
    except Exception as e:
        print(f"❌ Text generation failed: {e}")
        return False

if __name__ == "__main__":
    success = test_text_generation()
    exit(0 if success else 1)
