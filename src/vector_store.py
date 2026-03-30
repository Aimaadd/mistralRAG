"""FAISS vector store for embedding storage and retrieval."""

import os
import pickle
from typing import List, Tuple, Any, Optional
from dataclasses import dataclass

import numpy as np
import faiss

from .chunking import Chunk


@dataclass
class SearchResult:
    """Represents a search result with chunk and similarity score."""
    
    chunk: Chunk
    score: float
    rank: int


class FAISSVectorStore:
    """
    FAISS-based vector store for RAG embeddings.
    
    Uses cosine similarity via inner product on normalized vectors.
    """
    
    def __init__(self, embedding_dim: int = 1024):
        """
        Initialize the vector store.
        
        Args:
            embedding_dim: Dimension of embeddings (1024 for mistral-embed)
        """
        self.embedding_dim = embedding_dim
        self.index = None
        self.chunks: List[Chunk] = []
        self.metadata: List[dict] = []
        self._is_trained = False
    
    def create_index(self):
        """Create a new FAISS index for cosine similarity."""
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self._is_trained = True
    
    def add_embeddings(
        self,
        embeddings: List[List[float]],
        chunks: List[Chunk]
    ) -> int:
        """
        Add embeddings and associated chunks to the index.
        
        Args:
            embeddings: List of embedding vectors
            chunks: List of corresponding Chunk objects
            
        Returns:
            Number of embeddings added
        """
        if self.index is None:
            self.create_index()
        
        # Convert to numpy array
        embeddings_array = np.array(embeddings, dtype=np.float32)
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings_array)
        
        # Add to index
        self.index.add(embeddings_array)
        
        # Store chunks and metadata
        self.chunks.extend(chunks)
        
        for chunk in chunks:
            self.metadata.append({
                'chunk_id': chunk.chunk_id,
                'page_number': chunk.page_number,
                'source_file': chunk.source_file
            })
        
        return len(embeddings)
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5
    ) -> List[SearchResult]:
        """
        Search for similar embeddings.
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            
        Returns:
            List of SearchResult objects
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # Normalize query
        query_array = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_array)
        
        # Search
        scores, indices = self.index.search(query_array, top_k)
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0 or idx >= len(self.chunks):
                continue
                
            results.append(SearchResult(
                chunk=self.chunks[idx],
                score=float(score),
                rank=i + 1
            ))
        
        return results
    
    def save(self, path: str):
        """
        Save the vector store to disk.
        
        Args:
            path: Directory path to save files
        """
        os.makedirs(path, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, os.path.join(path, 'index.faiss'))
        
        # Save chunks and metadata
        with open(os.path.join(path, 'chunks.pkl'), 'wb') as f:
            pickle.dump(self.chunks, f)
        
        with open(os.path.join(path, 'metadata.pkl'), 'wb') as f:
            pickle.dump(self.metadata, f)
        
        # Save config
        config = {
            'embedding_dim': self.embedding_dim,
            'ntotal': self.index.ntotal
        }
        with open(os.path.join(path, 'config.pkl'), 'wb') as f:
            pickle.dump(config, f)
    
    @classmethod
    def load(cls, path: str) -> 'FAISSVectorStore':
        """
        Load a vector store from disk.
        
        Args:
            path: Directory path containing saved files
            
        Returns:
            Loaded FAISSVectorStore instance
        """
        # Load config
        with open(os.path.join(path, 'config.pkl'), 'rb') as f:
            config = pickle.load(f)
        
        store = cls(embedding_dim=config['embedding_dim'])
        
        # Load index
        store.index = faiss.read_index(os.path.join(path, 'index.faiss'))
        
        # Load chunks and metadata
        with open(os.path.join(path, 'chunks.pkl'), 'rb') as f:
            store.chunks = pickle.load(f)
        
        with open(os.path.join(path, 'metadata.pkl'), 'rb') as f:
            store.metadata = pickle.load(f)
        
        return store
    
    @property
    def count(self) -> int:
        """Return number of embeddings in the index."""
        return self.index.ntotal if self.index else 0
