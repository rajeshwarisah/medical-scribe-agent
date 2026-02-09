"""
Configuration module for Medical Scribe Agent.
Loads environment variables and provides LLM client abstraction.
"""

import os
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Configuration class for application settings."""

    # LLM Provider settings
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "anthropic")
    LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "claude-3-5-sonnet-20241022")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "4096"))

    # API Keys
    ANTHROPIC_API_KEY: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")

    # Ollama settings
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def validate(cls) -> None:
        """Validate that required configuration is present."""
        if cls.LLM_PROVIDER == "anthropic" and not cls.ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic")
        elif cls.LLM_PROVIDER == "openai" and not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        elif cls.LLM_PROVIDER == "ollama":
            # Ollama doesn't require API key, just validate the model name is set
            if not cls.LLM_MODEL_NAME:
                raise ValueError("LLM_MODEL_NAME is required when LLM_PROVIDER=ollama")
        elif cls.LLM_PROVIDER not in ["anthropic", "openai", "ollama"]:
            raise ValueError(f"Unsupported LLM_PROVIDER: {cls.LLM_PROVIDER}")


def get_llm_client():
    """
    Get the appropriate LLM client based on configuration.

    Returns:
        Language model instance compatible with LangChain
    """
    Config.validate()

    if Config.LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=Config.LLM_MODEL_NAME,
            temperature=Config.LLM_TEMPERATURE,
            max_tokens=Config.LLM_MAX_TOKENS,
            anthropic_api_key=Config.ANTHROPIC_API_KEY,
        )
    elif Config.LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=Config.LLM_MODEL_NAME,
            temperature=Config.LLM_TEMPERATURE,
            max_tokens=Config.LLM_MAX_TOKENS,
            openai_api_key=Config.OPENAI_API_KEY,
        )
    elif Config.LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        # For Ollama, we set parameters that will be used for all requests
        return ChatOllama(
            model=Config.LLM_MODEL_NAME,
            base_url=Config.OLLAMA_BASE_URL,
            temperature=Config.LLM_TEMPERATURE,
            num_predict=Config.LLM_MAX_TOKENS,
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {Config.LLM_PROVIDER}")


def invoke_chat_model(
    messages: List[Dict[str, str]],
    **kwargs
) -> str:
    """
    Invoke the configured chat model with messages.

    Args:
        messages: List of message dicts with 'role' and 'content' keys
        **kwargs: Additional arguments to pass to the model

    Returns:
        String response from the model
    """
    llm = get_llm_client()

    # Convert messages to LangChain format
    from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

    lc_messages = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            lc_messages.append(SystemMessage(content=content))
        elif role == "user":
            lc_messages.append(HumanMessage(content=content))
        elif role == "assistant":
            lc_messages.append(AIMessage(content=content))

    # For Ollama, filter out unsupported kwargs
    if Config.LLM_PROVIDER == "ollama":
        # Ollama doesn't support temperature/max_tokens as invoke kwargs
        # These are set during model initialization
        filtered_kwargs = {k: v for k, v in kwargs.items()
                          if k not in ['temperature', 'max_tokens']}
        response = llm.invoke(lc_messages, **filtered_kwargs)
    else:
        response = llm.invoke(lc_messages, **kwargs)

    return response.content


if __name__ == "__main__":
    # Test configuration
    try:
        Config.validate()
        print(f"✓ Configuration valid")
        print(f"  Provider: {Config.LLM_PROVIDER}")
        print(f"  Model: {Config.LLM_MODEL_NAME}")
        print(f"  Temperature: {Config.LLM_TEMPERATURE}")
        print(f"  Max Tokens: {Config.LLM_MAX_TOKENS}")
    except ValueError as e:
        print(f"✗ Configuration error: {e}")
