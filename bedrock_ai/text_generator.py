"""Text generation module using AWS Bedrock."""

import json
import time
from typing import Dict, Any, Optional, List, Iterator
from .config import Config


class TextGenerator:
    """Text generator using AWS Bedrock."""
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize TextGenerator.
        
        Args:
            config: Configuration instance. If None, creates a new one.
        """
        self.config = config or Config()
    
    def generate_text(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.7,
        top_p: float = 0.9,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Generate text from a prompt using AWS Bedrock.
        
        Args:
            prompt: Text prompt for generation
            max_tokens: Maximum number of tokens to generate (default: 1000)
            temperature: Controls randomness (0.0-1.0, default: 0.7)
            top_p: Controls diversity via nucleus sampling (default: 0.9)
            system_prompt: Optional system prompt to set context
            
        Returns:
            str: Generated text
            
        Raises:
            ValueError: If required parameters are missing or invalid
            RuntimeError: If text generation fails
        """
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        
        if not 0 <= temperature <= 1:
            raise ValueError("Temperature must be between 0 and 1")
        
        if not 0 <= top_p <= 1:
            raise ValueError("Top_p must be between 0 and 1")
        
        if max_tokens <= 0:
            raise ValueError("Max tokens must be positive")
        
        # Prepare the request body based on the model type
        model_id = self.config.text_model_id
        
        if model_id and "anthropic.claude" in model_id:
            body = self._prepare_claude_request(
                prompt, max_tokens, temperature, top_p, system_prompt
            )
        elif model_id and "amazon.titan" in model_id:
            body = self._prepare_titan_request(
                prompt, max_tokens, temperature, top_p
            )
        elif model_id and "amazon.nova" in model_id:
            body = self._prepare_nova_request(
                prompt, max_tokens, temperature, top_p, system_prompt
            )
        elif model_id and "ai21.j2" in model_id:
            body = self._prepare_ai21_request(
                prompt, max_tokens, temperature, top_p
            )
        elif model_id and "cohere.command" in model_id:
            body = self._prepare_cohere_request(
                prompt, max_tokens, temperature, top_p
            )
        else:
            # Default to Claude format since it's the most common
            body = self._prepare_claude_request(
                prompt, max_tokens, temperature, top_p, system_prompt
            )
        
        try:
            response = self.config.bedrock_runtime.invoke_model(
                modelId=model_id,
                body=json.dumps(body),
                guardrailVersion="DRAFT",
                contentType="application/json",
                accept="application/json"
            )
            
            response_body = json.loads(response['body'].read())
            generated_text = self._extract_text_from_response(response_body, model_id)
            
            print(f"Text generation completed successfully!")
            return generated_text
            
        except Exception as e:
            raise RuntimeError(f"Failed to generate text: {str(e)}") from e
    
    def generate_text_stream(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.7,
        top_p: float = 0.9,
        system_prompt: Optional[str] = None
    ) -> Iterator[str]:
        """
        Generate text from a prompt using AWS Bedrock with streaming.
        
        Args:
            prompt: Text prompt for generation
            max_tokens: Maximum number of tokens to generate (default: 1000)
            temperature: Controls randomness (0.0-1.0, default: 0.7)
            top_p: Controls diversity via nucleus sampling (default: 0.9)
            system_prompt: Optional system prompt to set context
            
        Yields:
            str: Generated text chunks as they become available
            
        Raises:
            ValueError: If required parameters are missing or invalid
            RuntimeError: If text generation fails
        """
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        
        if not 0 <= temperature <= 1:
            raise ValueError("Temperature must be between 0 and 1")
        
        if not 0 <= top_p <= 1:
            raise ValueError("Top_p must be between 0 and 1")
        
        if max_tokens <= 0:
            raise ValueError("Max tokens must be positive")
        
        # Prepare the request body based on the model type
        model_id = self.config.text_model_id
        
        if model_id and "anthropic.claude" in model_id:
            body = self._prepare_claude_request(
                prompt, max_tokens, temperature, top_p, system_prompt
            )
        elif model_id and "amazon.titan" in model_id:
            body = self._prepare_titan_request(
                prompt, max_tokens, temperature, top_p
            )
        elif model_id and "amazon.nova" in model_id:
            body = self._prepare_nova_request(
                prompt, max_tokens, temperature, top_p, system_prompt
            )
        elif model_id and "ai21.j2" in model_id:
            body = self._prepare_ai21_request(
                prompt, max_tokens, temperature, top_p
            )
        elif model_id and "cohere.command" in model_id:
            body = self._prepare_cohere_request(
                prompt, max_tokens, temperature, top_p
            )
        else:
            # Default to Claude format since it's the most common
            body = self._prepare_claude_request(
                prompt, max_tokens, temperature, top_p, system_prompt
            )
        
        try:
            response = self.config.bedrock_runtime.invoke_model_with_response_stream(
                modelId=model_id,
                body=json.dumps(body),
                contentType="application/json",
                accept="application/json"
            )
            
            # Process the streaming response
            stream = response.get('body')
            if stream:
                for event in stream:
                    chunk = event.get('chunk')
                    if chunk:
                        chunk_obj = json.loads(chunk.get('bytes', b'').decode('utf-8'))
                        
                        # Extract text from chunk based on model type
                        text_chunk = self._extract_text_from_stream_chunk(chunk_obj, model_id)
                        if text_chunk:
                            yield text_chunk
            
        except Exception as e:
            raise RuntimeError(f"Failed to generate streaming text: {str(e)}") from e
    
    def _extract_text_from_stream_chunk(self, chunk: Dict[str, Any], model_id: str) -> str:
        """Extract text from a streaming response chunk based on model type."""
        if model_id and "anthropic.claude" in model_id:
            # Claude streaming format
            if chunk.get("type") == "content_block_delta":
                delta = chunk.get("delta", {})
                return delta.get("text", "")
            elif chunk.get("type") == "message_delta":
                # Handle message-level deltas
                return ""
        elif model_id and "amazon.titan" in model_id:
            # Titan streaming format
            return chunk.get("outputText", "")
        elif model_id and "amazon.nova" in model_id:
            # Nova streaming format
            if chunk.get("contentBlockDelta"):
                delta = chunk["contentBlockDelta"]["delta"]
                return delta.get("text", "")
            return ""
        elif model_id and "ai21.j2" in model_id:
            # AI21 streaming format
            completions = chunk.get("completions", [])
            if completions:
                return completions[0].get("data", {}).get("text", "")
        elif model_id and "cohere.command" in model_id:
            # Cohere streaming format
            generations = chunk.get("generations", [])
            if generations:
                return generations[0].get("text", "")
        else:
            # Generic streaming format
            if "contentBlockDelta" in chunk:
                delta = chunk["contentBlockDelta"]["delta"]
                return delta.get("text", "")
            elif "text" in chunk:
                return chunk["text"]
            elif "content" in chunk:
                return chunk["content"]
            elif "generated_text" in chunk:
                return chunk["generated_text"]
        
        return ""
    
    def generate_text_stream_with_display(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.7,
        top_p: float = 0.9,
        system_prompt: Optional[str] = None,
        delay: float = 0.05
    ) -> str:
        """
        Generate text with streaming display (simulates real-time typing).
        
        Args:
            prompt: Text prompt for generation
            max_tokens: Maximum number of tokens to generate
            temperature: Controls randomness (0.0-1.0)
            top_p: Controls diversity via nucleus sampling
            system_prompt: Optional system prompt to set context
            delay: Delay between character display (seconds)
            
        Returns:
            str: Complete generated text
        """
        print(f"\n🔄 Generating text for: '{prompt}'")
        print("✨ Streaming response:")
        print("-" * 50)
        
        full_text = ""
        
        try:
            # Try streaming first
            for chunk in self.generate_text_stream(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                system_prompt=system_prompt
            ):
                # Display each character with a small delay for effect
                for char in chunk:
                    print(char, end='', flush=True)
                    full_text += char
                    time.sleep(delay)
            
        except Exception as streaming_error:
            print(f"\n⚠️  Streaming not available, falling back to regular generation...")
            print(f"Streaming error: {streaming_error}")
            
            # Fallback to regular generation
            full_text = self.generate_text(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                system_prompt=system_prompt
            )
            
            # Simulate streaming display for regular generation
            for char in full_text:
                print(char, end='', flush=True)
                time.sleep(delay)
        
        print("\n" + "-" * 50)
        print("✅ Generation complete!")
        
        return full_text
    
    def _prepare_claude_request(
        self, 
        prompt: str, 
        max_tokens: int, 
        temperature: float, 
        top_p: float,
        system_prompt: Optional[str]
    ) -> Dict[str, Any]:
        """Prepare request body for Claude models."""
        messages = [{"role": "user", "content": prompt}]
        
        body = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "anthropic_version": "bedrock-2023-05-31"
        }
        
        if system_prompt:
            body["system"] = system_prompt
            
        return body
    
    def _prepare_titan_request(
        self, 
        prompt: str, 
        max_tokens: int, 
        temperature: float, 
        top_p: float
    ) -> Dict[str, Any]:
        """Prepare request body for Amazon Titan models."""
        return {
            "inputText": prompt,
            "textGenerationConfig": {
                "maxTokenCount": max_tokens,
                "temperature": temperature,
                "topP": top_p,
                "stopSequences": []
            }
        }
    
    def _prepare_nova_request(
        self, 
        prompt: str, 
        max_tokens: int, 
        temperature: float, 
        top_p: float,
        system_prompt: Optional[str]
    ) -> Dict[str, Any]:
        """Prepare request body for Amazon Nova models."""
        messages = [{"role": "user", "content": [{"text": prompt}]}]
        
        body = {
            "messages": messages,
            "inferenceConfig": {
                "maxTokens": max_tokens,
                "temperature": temperature
                # Note: Nova models don't support top_p parameter
            }
        }
        
        if system_prompt:
            body["system"] = [{"text": system_prompt}]
            
        return body
    
    def _prepare_ai21_request(
        self, 
        prompt: str, 
        max_tokens: int, 
        temperature: float, 
        top_p: float
    ) -> Dict[str, Any]:
        """Prepare request body for AI21 models."""
        return {
            "prompt": prompt,
            "maxTokens": max_tokens,
            "temperature": temperature,
            "topP": top_p
        }
    
    def _prepare_cohere_request(
        self, 
        prompt: str, 
        max_tokens: int, 
        temperature: float, 
        top_p: float
    ) -> Dict[str, Any]:
        """Prepare request body for Cohere models."""
        return {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "p": top_p
        }
    
    def _prepare_generic_request(
        self, 
        prompt: str, 
        max_tokens: int, 
        temperature: float, 
        top_p: float
    ) -> Dict[str, Any]:
        """Prepare generic request body."""
        return {
            "schemaVersion": "messages-v1",
            "prompt": prompt,
            "inferenceConfig": {"maxTokens": max_tokens, "topP": top_p, "temperature": temperature}
        }
    
    def _extract_text_from_response(self, response_body: Dict[str, Any], model_id: str) -> str:
        """Extract generated text from the response based on model type."""
        if model_id and "anthropic.claude" in model_id:
            return response_body.get("content", [{}])[0].get("text", "")
        elif model_id and "amazon.titan" in model_id:
            return response_body.get("results", [{}])[0].get("outputText", "")
        elif model_id and "amazon.nova" in model_id:
            return response_body.get("output", {}).get("message", {}).get("content", [{}])[0].get("text", "")
        elif model_id and "ai21.j2" in model_id:
            return response_body.get("completions", [{}])[0].get("data", {}).get("text", "")
        elif model_id and "cohere.command" in model_id:
            return response_body.get("generations", [{}])[0].get("text", "")
        else:
            # Default to Claude format or try common response formats
            if "content" in response_body and response_body["content"]:
                return response_body["content"][0].get("text", "")
            elif "text" in response_body:
                return response_body["text"]
            elif "generated_text" in response_body:
                return response_body["generated_text"]
            else:
                return str(response_body)
    
    def generate_multiple_texts(
        self,
        prompts: List[str],
        max_tokens: int = 1000,
        temperature: float = 0.7,
        top_p: float = 0.9,
        system_prompt: Optional[str] = None
    ) -> List[str]:
        """
        Generate text for multiple prompts.
        
        Args:
            prompts: List of text prompts
            max_tokens: Maximum number of tokens to generate per prompt
            temperature: Controls randomness (0.0-1.0)
            top_p: Controls diversity via nucleus sampling
            system_prompt: Optional system prompt to set context
            
        Returns:
            List[str]: List of generated texts corresponding to each prompt
        """
        results = []
        for i, prompt in enumerate(prompts):
            try:
                print(f"Generating text for prompt {i+1}/{len(prompts)}...")
                text = self.generate_text(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    system_prompt=system_prompt
                )
                results.append(text)
            except Exception as e:
                print(f"Error generating text for prompt {i+1}: {e}")
                results.append(f"Error: {str(e)}")
        
        return results
