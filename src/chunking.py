"""Text chunking module for splitting PDF text into RAG-ready chunks."""

from typing import List, Dict, Any
from dataclasses import dataclass


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    
    text: str
    chunk_id: int
    page_number: int
    source_file: str
    start_char: int
    end_char: int


def chunk_by_character(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    page_number: int = 0,
    source_file: str = "unknown"
) -> List[Chunk]:
    """
    Split text into overlapping chunks by character count.
    
    Args:
        text: The text to chunk
        chunk_size: Maximum characters per chunk
        chunk_overlap: Number of overlapping characters between chunks
        page_number: Source page number
        source_file: Source file name
        
    Returns:
        List of Chunk objects
    """
    chunks = []
    start = 0
    chunk_id = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]
        
        # Try to break at sentence boundary
        if end < len(text):
            last_period = chunk_text.rfind('.')
            last_newline = chunk_text.rfind('\n')
            break_point = max(last_period, last_newline)
            
            if break_point > chunk_size // 2:  # Only if we're past halfway
                end = start + break_point + 1
                chunk_text = text[start:end]
        
        chunks.append(Chunk(
            text=chunk_text.strip(),
            chunk_id=chunk_id,
            page_number=page_number,
            source_file=source_file,
            start_char=start,
            end_char=end
        ))
        
        start = end - chunk_overlap
        chunk_id += 1
        
        # Prevent infinite loop if overlap >= chunk_size
        if chunk_overlap >= chunk_size:
            break
    
    return chunks


def chunk_from_pdf_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    source_file: str = "unknown"
) -> List[Chunk]:
    """
    Chunk text extracted from PDF pages.
    
    Args:
        pages: List of dicts with 'text' and 'page_number' keys
        chunk_size: Maximum characters per chunk
        chunk_overlap: Number of overlapping characters between chunks
        source_file: Source file name
        
    Returns:
        List of Chunk objects
    """
    all_chunks = []
    global_chunk_id = 0
    
    for page_data in pages:
        text = page_data.get('text', '')
        page_number = page_data.get('page_number', 0)
        
        if not text.strip():
            continue
            
        page_chunks = chunk_by_character(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            page_number=page_number,
            source_file=source_file
        )
        
        # Re-index chunks globally
        for chunk in page_chunks:
            chunk.chunk_id = global_chunk_id
            global_chunk_id += 1
        
        all_chunks.extend(page_chunks)
    
    return all_chunks


def extract_pages_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extract text from each page of a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        List of dicts with 'text' and 'page_number' keys
    """
    from pypdf import PdfReader
    
    reader = PdfReader(pdf_path)
    pages = []
    
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        pages.append({
            'text': text,
            'page_number': i + 1  # 1-indexed
        })
    
    return pages
