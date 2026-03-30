"""Command-line interface for mistralRAG."""

import click
import os
import sys

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag import MistralRAG
from src.chunking import extract_pages_from_pdf, chunk_from_pdf_pages


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """mistralRAG - PDF Document Q&A with Mistral AI."""
    pass


@cli.command()
@click.option('--path', '-p', 'pdf_path', required=True, help='Path to PDF file to index')
@click.option('--output', '-o', default='./rag_index', help='Output directory for index')
@click.option('--chunk-size', default=1000, help='Characters per chunk')
@click.option('--overlap', default=200, help='Overlap between chunks')
def index(pdf_path, output, chunk_size, overlap):
    """Index a PDF file for RAG."""
    if not os.path.exists(pdf_path):
        click.echo(f"Error: File not found: {pdf_path}")
        return
    
    click.echo(f"Indexing {pdf_path}...")
    
    rag = MistralRAG(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        index_path=output
    )
    
    chunks = rag.index_pdf(pdf_path)
    click.echo(f"Indexed {chunks} chunks")
    
    rag.save(output)
    click.echo(f"Index saved to {output}")


@cli.command()
@click.option('--query', '-q', required=True, help='Question to ask')
@click.option('--index-path', '-i', default='./rag_index', help='Path to index directory')
@click.option('--top-k', default=3, help='Number of context chunks')
def ask(query, index_path, top_k):
    """Ask a question about indexed documents."""
    if not os.path.exists(index_path):
        click.echo(f"Error: Index not found at {index_path}")
        click.echo("Run 'index' command first to index a PDF.")
        return
    
    rag = MistralRAG(index_path=index_path)
    rag.load(index_path)
    
    response = rag.query(query, top_k=top_k)
    click.echo("\n" + response.answer)


@cli.command()
@click.option('--path', '-p', required=True, help='Path to PDF file')
@click.option('--chunk-size', default=1000, help='Characters per chunk')
def preview(path, chunk_size):
    """Preview chunks from a PDF without indexing."""
    if not os.path.exists(path):
        click.echo(f"Error: File not found: {path}")
        return
    
    pages = extract_pages_from_pdf(path)
    chunks = chunk_from_pdf_pages(
        pages,
        chunk_size=chunk_size,
        chunk_overlap=200,
        source_file=os.path.basename(path)
    )
    
    click.echo(f"PDF: {path}")
    click.echo(f"Pages: {len(pages)}")
    click.echo(f"Chunks: {len(chunks)}")
    click.echo("\n--- Chunk Preview ---\n")
    
    for i, chunk in enumerate(chunks[:5]):
        click.echo(f"Chunk {i} (Page {chunk.page_number}):")
        click.echo(f"  {chunk.text[:150]}...")
        click.echo()


@cli.command()
@click.option('--path', help='Path to file to check')
@click.option('--link', help='URL to validate')
def check(path, link):
    """Check file existence or validate a link."""
    if path:
        if os.path.exists(path):
            click.echo(f"✓ {path} exists")
        else:
            click.echo(f"✗ {path} not found")
    
    if link:
        import requests
        try:
            response = requests.get(link, timeout=10)
            if response.status_code == 200:
                click.echo(f"✓ {link} is accessible")
            else:
                click.echo(f"✗ {link} returned status {response.status_code}")
        except Exception as e:
            click.echo(f"✗ {link} error: {e}")


if __name__ == '__main__':
    cli()
