"""Main RAG module for document indexing and querying."""

import os
from typing import List, Optional
from dataclasses import dataclass

from .chunking import Chunk, extract_pages_from_pdf, chunk_from_pdf_pages
from .embeddings import generate_embeddings, get_client
from .vector_store import FAISSVectorStore, SearchResult

from mistralai import Mistral


@dataclass
class RAGResponse:
    """Response from a RAG query."""
    
    answer: str
    sources: List[SearchResult]
    query: str


class MistralRAG:
    """
    RAG system using Mistral AI for embeddings and completions.
    """
    
    def __init__(
        self,
        api_key: str = None,
        embedding_model: str = "mistral-embed",
        completion_model: str = "mistral-large-latest",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        index_path: str = None
    ):
        """
        Initialize the RAG system.
        
        Args:
            api_key: Mistral API key
            embedding_model: Model for embeddings
            completion_model: Model for completions
            chunk_size: Characters per chunk
            chunk_overlap: Overlap between chunks
            index_path: Path to load/save vector index
        """
        self.client = get_client(api_key)
        self.embedding_model = embedding_model
        self.completion_model = completion_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.vector_store = FAISSVectorStore()
        self.index_path = index_path or "./rag_index"
        self.documents_processed = 0
    
    def index_pdf(self, pdf_path: str) -> int:
        """
        Index a PDF document for RAG.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Number of chunks indexed
        """
        # Extract text from PDF
        pages = extract_pages_from_pdf(pdf_path)
        
        # Chunk the text
        chunks = chunk_from_pdf_pages(
            pages,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            source_file=os.path.basename(pdf_path)
        )
        
        if not chunks:
            return 0
        
        # Generate embeddings
        texts = [chunk.text for chunk in chunks]
        embeddings = generate_embeddings(
            texts=texts,
            model=self.embedding_model,
            client=self.client
        )
        
        # Add to vector store
        self.vector_store.add_embeddings(embeddings, chunks)
        self.documents_processed += 1
        
        return len(chunks)
    
    def index_directory(self, dir_path: str, pattern: str = "*.pdf") -> int:
        """
        Index all PDFs in a directory.
        
        Args:
            dir_path: Directory path
            pattern: File pattern to match
            
        Returns:
            Total number of chunks indexed
        """
        import glob
        
        total_chunks = 0
        pdf_files = glob.glob(os.path.join(dir_path, pattern))
        
        for pdf_path in pdf_files:
            chunks = self.index_pdf(pdf_path)
            total_chunks += chunks
            print(f"Indexed {pdf_path}: {chunks} chunks")
        
        return total_chunks
    
    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """
        Search for relevant document chunks.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of search results
        """
        # Generate query embedding
        query_embedding = generate_embeddings(
            texts=query,
            model=self.embedding_model,
            client=self.client
        )
        
        # Search vector store
        results = self.vector_store.search(query_embedding, top_k)
        
        return results
    
    def query(self, question: str, top_k: int = 5) -> RAGResponse:
        """
        Query the indexed documents with RAG.
        
        Args:
            question: User question
            top_k: Number of context chunks to retrieve
            
        Returns:
            RAGResponse with answer and sources
        """
        # Search for relevant context
        results = self.search(question, top_k)
        
        if not results:
            return RAGResponse(
                answer="No documents indexed. Please index a PDF first.",
                sources=[],
                query=question
            )
        
        # Build context from search results
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(
                f"[Source {i}] (Page {result.chunk.page_number} of {result.chunk.source_file}):\n"
                f"{result.chunk.text}"
            )
        
        context = "\n\n".join(context_parts)
        
        # Build RAG prompt
        prompt = self._build_rag_prompt(question, context)
        
        # Get completion from Mistral
        response = self.client.chat.complete(
            model=self.completion_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant that answers questions based on the provided context. Always cite your sources using [Source X] notation."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        
        answer = response.choices[0].message.content
        
        return RAGResponse(
            answer=answer,
            sources=results,
            query=question
        )
    
    def _build_rag_prompt(self, question: str, context: str) -> str:
        """Build the RAG prompt with context."""
        return f"""Based on the following context from indexed documents, answer the question.
If the answer cannot be found in the context, say so clearly.

## Context:
{context}

## Question:
{question}

## Answer:
"""
    
    def save(self, path: str = None):
        """Save the vector store to disk."""
        save_path = path or self.index_path
        self.vector_store.save(save_path)
        print(f"Index saved to {save_path}")
    
    def load(self, path: str = None):
        """Load the vector store from disk."""
        load_path = path or self.index_path
        self.vector_store = FAISSVectorStore.load(load_path)
        print(f"Index loaded from {load_path}")
