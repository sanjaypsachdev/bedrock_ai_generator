"""Examples of text generation using the bedrock_ai package."""

import sys
import os

# Add the parent directory to the path so we can import bedrock_ai
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bedrock_ai import TextGenerator, Config


def example_basic_text_generation():
    """Example of basic text generation."""
    print("=== Basic Text Generation ===")
    
    config = Config()
    text_generator = TextGenerator(config)
    
    prompt = "Write a haiku about artificial intelligence"
    
    try:
        generated_text = text_generator.generate_text(
            prompt=prompt,
            max_tokens=100,
            temperature=0.8
        )
        
        print(f"Prompt: {prompt}")
        print(f"Generated text:\n{generated_text}")
        
    except Exception as e:
        print(f"Error: {e}")


def example_creative_writing():
    """Example of creative writing with system prompt."""
    print("\n=== Creative Writing with System Prompt ===")
    
    config = Config()
    text_generator = TextGenerator(config)
    
    system_prompt = "You are a creative writer specializing in science fiction stories."
    prompt = "Write a short story about a time traveler who accidentally changes history"
    
    try:
        generated_text = text_generator.generate_text(
            prompt=prompt,
            max_tokens=800,
            temperature=0.9,
            top_p=0.95,
            system_prompt=system_prompt
        )
        
        print(f"System prompt: {system_prompt}")
        print(f"Prompt: {prompt}")
        print(f"Generated story:\n{generated_text}")
        
    except Exception as e:
        print(f"Error: {e}")


def example_technical_writing():
    """Example of technical writing with lower temperature."""
    print("\n=== Technical Writing ===")
    
    config = Config()
    text_generator = TextGenerator(config)
    
    prompt = "Explain how machine learning works in simple terms for beginners"
    
    try:
        generated_text = text_generator.generate_text(
            prompt=prompt,
            max_tokens=500,
            temperature=0.3,  # Lower temperature for more focused output
            top_p=0.8
        )
        
        print(f"Prompt: {prompt}")
        print(f"Generated explanation:\n{generated_text}")
        
    except Exception as e:
        print(f"Error: {e}")


def example_multiple_prompts():
    """Example of generating text for multiple prompts."""
    print("\n=== Multiple Prompts ===")
    
    config = Config()
    text_generator = TextGenerator(config)
    
    prompts = [
        "Write a product description for a smart water bottle",
        "Create a motivational quote about perseverance",
        "Explain the benefits of renewable energy"
    ]
    
    try:
        results = text_generator.generate_multiple_texts(
            prompts=prompts,
            max_tokens=200,
            temperature=0.7
        )
        
        for i, (prompt, result) in enumerate(zip(prompts, results), 1):
            print(f"\n--- Result {i} ---")
            print(f"Prompt: {prompt}")
            print(f"Generated text: {result}")
        
    except Exception as e:
        print(f"Error: {e}")


def example_code_generation():
    """Example of code generation."""
    print("\n=== Code Generation ===")
    
    config = Config()
    text_generator = TextGenerator(config)
    
    prompt = "Write a Python function that calculates the factorial of a number using recursion. Include docstring and error handling."
    
    try:
        generated_text = text_generator.generate_text(
            prompt=prompt,
            max_tokens=400,
            temperature=0.2,  # Very low temperature for precise code
            top_p=0.9
        )
        
        print(f"Prompt: {prompt}")
        print(f"Generated code:\n{generated_text}")
        
    except Exception as e:
        print(f"Error: {e}")


def main():
    """Run all text generation examples."""
    try:
        example_basic_text_generation()
        example_creative_writing()
        example_technical_writing()
        example_multiple_prompts()
        example_code_generation()
        
        print("\n" + "="*60)
        print("All examples completed successfully!")
        
        return 0
        
    except Exception as e:
        print(f"Error running examples: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
