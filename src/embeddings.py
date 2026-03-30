"""Embedding generation module using Mistral AI API."""

import os
from typing import List, Union
from getpass import getpass

from mistralai import Mistral


def get_client(api_key: str = None) -> Mistral:
    """
    Create a Mistral AI client.
    
    Args:
        api_key: Mistral API key. If None, checks MISTRAL_API_KEY env var,
                 then prompts user.
    
    Returns:
        Mistral client instance
    """
    if api_key is None:
        api_key = os.getenv("MISTRAL_API_KEY")
    
    if api_key is None:
        api_key = getpass("Enter your Mistral AI API key: ")
    
    return Mistral(api_key=api_key)


def generate_embeddings(
    texts: Union[str, List[str]],
    model: str = "mistral-embed",
    client: Mistral = None,
    api_key: str = None
) -> Union[List[float], List[List[float]]]:
    """
    Generate embeddings for text using Mistral AI.
    
    Args:
        texts: Single text or list of texts to embed
        model: Embedding model name (default: mistral-embed)
        client: Existing Mistral client (optional)
        api_key: API key (used if client not provided)
    
    Returns:
        Single embedding vector or list of vectors
    """
    if client is None:
        client = get_client(api_key)
    
    # Handle single text input
    single_input = isinstance(texts, str)
    input_texts = [texts] if single_input else texts
    
    # Batch embedding request
    response = client.embeddings.create(
        model=model,
        inputs=input_texts
    )
    
    embeddings = [data.embedding for data in response.data]
    
    return embeddings[0] if single_input else embeddings


def generate_embeddings_batched(
    texts: List[str],
    model: str = "mistral-embed",
    batch_size: int = 100,
    client: Mistral = None,
    api_key: str = None
) -> List[List[float]]:
    """
    Generate embeddings for a large list of texts in batches.
    
    Args:
        texts: List of texts to embed
        model: Embedding model name
        batch_size: Number of texts per API call
        client: Existing Mistral client
        api_key: API key
    
    Returns:
        List of embedding vectors
    """
    if client is None:
        client = get_client(api_key)
    
    all_embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_embeddings = generate_embeddings(
            texts=batch,
            model=model,
            client=client
        )
        all_embeddings.extend(batch_embeddings)
    
    return all_embeddings
