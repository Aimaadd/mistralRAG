# mistralRAG

> **Minimalist Retrieval-Augmented Generation (RAG) with Mistral AI for PDF documents**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A lightweight, modular RAG system that enables intelligent question-answering over PDF documents using Mistral AI's embedding and completion APIs. Extract text, generate semantic embeddings, store in FAISS vector index, and retrieve context-grounded answers.

---

## Table of Contents

- [Features](#features)
- [Quick Start](#quick-start)
- [Installation](#installation)
- [Usage](#usage)
  - [Interactive Mode](#interactive-mode)
  - [CLI Commands](#cli-commands)
  - [Python API](#python-api)
- [Architecture](#architecture)
- [How It Works](#how-it-works)
- [Configuration](#configuration)
- [Examples](#examples)
- [API Reference](#api-reference)
- [Getting a Mistral API Key](#getting-a-mistral-api-key)
- [Troubleshooting](#troubleshooting)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [Contributing](#contributing)
- [License](#license)

---

## Features

- 📄 **PDF Indexing** - Extract and intelligently chunk text from PDF documents with configurable overlap
- 🔍 **Semantic Search** - Find relevant passages using AI-powered vector embeddings
- 💬 **Q&A Interface** - Ask questions and get answers grounded in your documents with source citations
- 🖥️ **CLI Tools** - Full command-line interface for all operations
- 💾 **Persistent Index** - Save and load vector indexes for reuse without re-embedding
- 🧩 **Modular Design** - Clean separation of concerns for easy extension
- ⚡ **Fast Retrieval** - FAISS-powered similarity search for instant results

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/Aimaadd/mistralRAG.git
cd mistralRAG

# 2. Activate virtual environment
source mistralRAG/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your Mistral API key
export MISTRAL_API_KEY="your-api-key-here"

# 5. Index a PDF document
python CLI/main.py index --path document.pdf

# 6. Ask questions!
python CLI/main.py ask --query "What is the total amount due?"
```

---

## Installation

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)
- Mistral AI API key

### Setup

```bash
# Navigate to project directory
cd mistralRAG

# Activate the virtual environment
source mistralRAG/bin/activate

# Install all dependencies
pip install -r requirements.txt

# Verify installation
python -c "from src.rag import MistralRAG; print('Installation successful!')"
```

### Environment Setup

Set your Mistral API key as an environment variable:

**Linux/macOS:**
```bash
export MISTRAL_API_KEY="your-api-key-here"
```

**Windows (PowerShell):**
```powershell
$env:MISTRAL_API_KEY="your-api-key-here"
```

**Windows (Command Prompt):**
```cmd
set MISTRAL_API_KEY=your-api-key-here
```

---

## Usage

### Interactive Mode

Launch an interactive Q&A session with a PDF:

```bash
python app.py
```

**Example Session:**
```
==================================================
mistralRAG - PDF Document Q&A
==================================================

Indexing test.pdf...
Indexed 2 chunks from test.pdf

Enter your questions below (type 'quit' to exit):

> What is the invoice number?

The invoice number is **STR-0000191796**.

> Who is this billed to?

The bill is addressed to **Aimad Bentayeb** [Source 1][Source 2].

> What is the payment status?

The invoice has been paid on **13/10/2025**. The amount due is **USD 0.00** [Source 2].

> quit
Goodbye!
```

---

### CLI Commands

The CLI provides four main commands for working with PDF documents.

#### 1. `index` - Index a PDF for RAG

Index a PDF file to make it searchable:

```bash
python CLI/main.py index --path document.pdf
```

**Options:**

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--path` | `-p` | *(required)* | Path to the PDF file to index |
| `--output` | `-o` | `./rag_index` | Output directory for the vector index |
| `--chunk-size` | - | `1000` | Number of characters per chunk |
| `--overlap` | - | `200` | Overlap between consecutive chunks |

**Examples:**
```bash
# Basic indexing
python CLI/main.py index --path invoice.pdf

# Custom chunk size and output directory
python CLI/main.py index --path report.pdf --chunk-size 500 --overlap 100 --output ./my_index

# Index multiple documents (run separately)
python CLI/main.py index --path doc1.pdf --output ./combined_index
python CLI/main.py index --path doc2.pdf --output ./combined_index
```

---

#### 2. `ask` - Ask a Question

Query your indexed documents:

```bash
python CLI/main.py ask --query "Your question here"
```

**Options:**

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--query` | `-q` | *(required)* | The question to ask |
| `--index-path` | `-i` | `./rag_index` | Path to the index directory |
| `--top-k` | - | `3` | Number of context chunks to retrieve |

**Examples:**
```bash
# Simple query
python CLI/main.py ask --query "What is the due date?"

# Custom index and more context
python CLI/main.py ask --query "Summarize the payment terms" --index-path ./my_index --top-k 5

# Using short options
python CLI/main.py ask -q "Who is the vendor?" -i ./rag_index -k 3
```

---

#### 3. `preview` - Preview PDF Chunks

View how a PDF will be chunked without indexing:

```bash
python CLI/main.py preview --path document.pdf
```

**Options:**

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--path` | `-p` | *(required)* | Path to the PDF file |
| `--chunk-size` | - | `1000` | Characters per chunk for preview |

**Example Output:**
```
PDF: document.pdf
Pages: 3
Chunks: 12

--- Chunk Preview ---

Chunk 0 (Page 1):
  This document contains the terms and conditions for the service agreement...

Chunk 1 (Page 1):
  The payment shall be due within 30 days of invoice receipt...

Chunk 2 (Page 2):
  All disputes arising from this agreement shall be resolved through...
```

---

#### 4. `check` - Verify File or Link

Check if a file exists or validate a URL:

```bash
# Check file existence
python CLI/main.py check --path document.pdf

# Validate a URL
python CLI/main.py check --link https://example.com/file.pdf

# Check both
python CLI/main.py check --path doc.pdf --link https://example.com
```

---

### Python API

Use the `MistralRAG` class directly in your Python code for full control.

#### Basic Usage

```python
from src.rag import MistralRAG

# Initialize the RAG system
rag = MistralRAG(
    chunk_size=1000,      # Characters per chunk
    chunk_overlap=200     # Overlap between chunks
)

# Index a PDF
chunks_count = rag.index_pdf("document.pdf")
print(f"Indexed {chunks_count} chunks")

# Query the indexed document
response = rag.query("What is the total amount?")
print(response.answer)
```

#### Advanced Usage

```python
from src.rag import MistralRAG, RAGResponse

# Initialize with custom models
rag = MistralRAG(
    api_key="your-api-key",           # Or use MISTRAL_API_KEY env var
    embedding_model="mistral-embed",
    completion_model="mistral-large-latest",
    chunk_size=800,
    chunk_overlap=150,
    index_path="./my_index"
)

# Index multiple PDFs
total_chunks = rag.index_directory("./pdfs", pattern="*.pdf")
print(f"Indexed {total_chunks} total chunks")

# Save the index for later use
rag.save("./my_index")

# ... later, load the index ...
rag.load("./my_index")

# Perform a query with custom parameters
response: RAGResponse = rag.query(
    question="What are the payment terms?",
    top_k=5  # Retrieve 5 most relevant chunks
)

# Access response details
print(f"Answer: {response.answer}")
print(f"Query: {response.query}")
print(f"Sources: {len(response.sources)}")

# Inspect individual sources
for source in response.sources:
    print(f"\nSource {source.rank} (Page {source.chunk.page_number}):")
    print(f"  Similarity: {source.score:.4f}")
    print(f"  Text: {source.chunk.text[:200]}...")
```

#### Semantic Search Only

```python
# Just search without generating an answer
results = rag.search("payment terms", top_k=3)

for result in results:
    print(f"Rank {result.rank}: Score {result.score:.4f}")
    print(f"  Page {result.chunk.page_number} of {result.chunk.source_file}")
```

#### Response Object

```python
@dataclass
class RAGResponse:
    answer: str              # Generated answer from Mistral
    sources: List[SearchResult]  # Referenced chunks
    query: str               # Original query
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           mistralRAG Architecture                        │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────┐
│   PDF       │────▶│   Chunking   │────▶│  Embedding  │────▶│  FAISS   │
│  (Input)    │     │   Module     │     │  (Mistral)  │     │  Index   │
│             │     │              │     │             │     │          │
│ • Extract   │     │ • Split text │     │ • mistral-  │     │ • Store  │
│   text      │     │ • Overlap    │     │   embed     │     │ • Search │
│ • Pages     │     │ • Metadata   │     │ • 1024-dim  │     │ • cosine │
└─────────────┘     └──────────────┘     └─────────────┘     └──────────┘
                                                                   │
                                                                   │
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌────┴─────┐
│   Answer    │◀────│  Completion  │◀────│  Retrieval  │◀────│  Query   │
│ (Generated) │     │   (Mistral)  │     │  (top-k)    │     │ (Input)  │
│             │     │              │     │             │     │          │
│ • Context-  │     │ • mistral-   │     │ • Embed     │     │ • Embed  │
│   grounded  │     │   large      │     │ • Search    │     │ • Search │
│ • Cited     │     │ • Generate   │     │ • Rank      │     │ • Top-k  │
└─────────────┘     └──────────────┘     └─────────────┘     └──────────┘
```

---

## How It Works

### 1. Document Ingestion

```
PDF File → Text Extraction → Chunking → Metadata Attachment
```

- **Text Extraction**: Uses PyPDF to extract text from each page
- **Chunking**: Splits text into overlapping chunks (default: 1000 chars, 200 overlap)
- **Boundary Detection**: Attempts to break at sentence boundaries (periods, newlines)
- **Metadata**: Tracks page number, source file, character positions

### 2. Embedding Generation

```
Text Chunks → Mistral API → Vector Embeddings (1024 dimensions)
```

- Each chunk is sent to Mistral's `mistral-embed` API
- Returns 1024-dimensional vector representing semantic meaning
- Vectors are L2-normalized for cosine similarity

### 3. Vector Storage

```
Embeddings → FAISS Index → Persistent Storage
```

- FAISS `IndexFlatIP` for inner product (cosine similarity)
- Chunks and metadata stored alongside vectors
- Index can be saved/loaded for reuse

### 4. Query Processing

```
Question → Embed → Search → Retrieve → Generate Answer
```

1. **Embed Query**: User question embedded using same model
2. **Similarity Search**: FAISS finds top-k most similar chunks
3. **Context Building**: Retrieved chunks formatted with source info
4. **Answer Generation**: Mistral LLM generates grounded response

### 5. Response Generation

The RAG prompt structure:

```
System: You are a helpful assistant that answers based on context.
        Cite sources using [Source X] notation.

User: Based on the following context, answer the question.

## Context:
[Source 1] (Page 1 of document.pdf):
<chunk text>

[Source 2] (Page 2 of document.pdf):
<chunk text>

## Question:
<user question>

## Answer:
```

---

## Configuration

| Parameter | Default | Description | Valid Range |
|-----------|---------|-------------|-------------|
| `chunk_size` | 1000 | Characters per chunk | 100 - 4000 |
| `chunk_overlap` | 200 | Overlap between chunks | 0 - chunk_size |
| `embedding_model` | `mistral-embed` | Mistral embedding model | - |
| `completion_model` | `mistral-large-latest` | Mistral completion model | - |
| `top_k` | 3 | Context chunks for RAG | 1 - 10 |
| `index_path` | `./rag_index` | Default index directory | - |

### Tuning Recommendations

**For short documents (1-5 pages):**
- `chunk_size`: 500-800
- `chunk_overlap`: 100-150
- `top_k`: 2-3

**For long documents (10+ pages):**
- `chunk_size`: 1000-1500
- `chunk_overlap`: 200-300
- `top_k`: 4-5

**For precise fact retrieval:**
- Smaller chunks (300-500)
- Lower overlap (50-100)
- Higher top_k (5-7)

---

## Examples

### Example 1: Invoice Analysis

```bash
# Index an invoice
python CLI/main.py index --path invoice.pdf

# Common queries
python CLI/main.py ask --query "What is the invoice number?"
python CLI/main.py ask --query "What is the total amount due?"
python CLI/main.py ask --query "When is the payment due?"
python CLI/main.py ask --query "Who is the vendor?"
python CLI/main.py ask --query "Has this invoice been paid?"
```

### Example 2: Research Paper Q&A

```bash
# Index research paper
python CLI/main.py index --path paper.pdf --chunk-size 800

# Query the paper
python CLI/main.py ask --query "What is the main contribution?"
python CLI/main.py ask --query "What dataset was used?"
python CLI/main.py ask --query "What are the key findings?"
python CLI/main.py ask --query "What is the accuracy on test set?"
```

### Example 3: Contract Review

```bash
# Index contract
python CLI/main.py index --path contract.pdf --chunk-size 600 --overlap 150

# Query terms
python CLI/main.py ask --query "What is the termination clause?"
python CLI/main.py ask --query "What are the payment terms?"
python CLI/main.py ask --query "What is the liability limit?"
python CLI/main.py ask --query "What is the governing law?"
```

### Example 4: Python API Batch Processing

```python
from src.rag import MistralRAG

# Initialize
rag = MistralRAG()

# Index multiple documents
documents = ["doc1.pdf", "doc2.pdf", "doc3.pdf"]
for doc in documents:
    chunks = rag.index_pdf(doc)
    print(f"Indexed {doc}: {chunks} chunks")

# Save combined index
rag.save("./combined_index")

# Query across all documents
questions = [
    "What is the main topic?",
    "What are the key dates?",
    "Who are the parties involved?"
]

for q in questions:
    response = rag.query(q, top_k=5)
    print(f"\nQ: {q}")
    print(f"A: {response.answer}")
```

---

## API Reference

### MistralRAG Class

```python
class MistralRAG:
    """RAG system using Mistral AI for embeddings and completions."""
    
    def __init__(
        self,
        api_key: str = None,
        embedding_model: str = "mistral-embed",
        completion_model: str = "mistral-large-latest",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        index_path: str = None
    )
    
    def index_pdf(self, pdf_path: str) -> int:
        """Index a PDF document. Returns number of chunks indexed."""
    
    def index_directory(self, dir_path: str, pattern: str = "*.pdf") -> int:
        """Index all PDFs in a directory. Returns total chunks."""
    
    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Search for relevant chunks. Returns list of SearchResult."""
    
    def query(self, question: str, top_k: int = 5) -> RAGResponse:
        """Query with RAG. Returns RAGResponse with answer and sources."""
    
    def save(self, path: str = None):
        """Save the vector index to disk."""
    
    def load(self, path: str = None):
        """Load the vector index from disk."""
```

### SearchResult Class

```python
@dataclass
class SearchResult:
    chunk: Chunk      # The retrieved text chunk
    score: float      # Similarity score (higher = more similar)
    rank: int         # Rank in results (1 = most similar)
```

### Chunk Class

```python
@dataclass
class Chunk:
    text: str         # The chunk text
    chunk_id: int     # Unique identifier
    page_number: int  # Source page number
    source_file: str  # Source file name
    start_char: int   # Start character position
    end_char: int     # End character position
```

### RAGResponse Class

```python
@dataclass
class RAGResponse:
    answer: str           # Generated answer
    sources: List[SearchResult]  # Referenced chunks
    query: str            # Original query
```

---

## Getting a Mistral API Key

1. **Visit Mistral AI Platform**
   - Go to [https://console.mistral.ai/](https://console.mistral.ai/)

2. **Sign Up / Log In**
   - Create an account or sign in with existing credentials

3. **Navigate to API Keys**
   - Click on your profile → **API Keys**

4. **Create New Key**
   - Click "Create API Key"
   - Give it a descriptive name (e.g., "mistralRAG")
   - Copy the generated key immediately

5. **Set Environment Variable**
   ```bash
   export MISTRAL_API_KEY="your-copied-key"
   ```

6. **Verify Key Works**
   ```bash
   python -c "from src.embeddings import generate_embeddings; print(generate_embeddings('test', api_key='your-key')[:5])"
   ```

### Pricing

Check current pricing at [Mistral AI Pricing](https://mistral.ai/technology/#pricing)

- **Embeddings**: Charged per input token
- **Completions**: Charged per input + output tokens

---

## Troubleshooting

### Common Issues

#### "API error occurred: Status 401"

**Cause**: Invalid or expired API key

**Solution**:
```bash
# Verify your API key is set
echo $MISTRAL_API_KEY

# Test the key
python -c "from mistralai import Mistral; c = Mistral(api_key='$MISTRAL_API_KEY'); print('OK')"
```

#### "Index not found at ./rag_index"

**Cause**: No index exists at the specified path

**Solution**:
```bash
# Run index command first
python CLI/main.py index --path document.pdf

# Or specify correct path
python CLI/main.py ask --query "..." --index-path /correct/path
```

#### "No chunks created" or "Indexed 0 chunks"

**Cause**: PDF may be empty, image-only, or encrypted

**Solution**:
- Check if PDF has extractable text: `python CLI/main.py preview --path document.pdf`
- Image PDFs require OCR preprocessing
- Encrypted PDFs need to be unlocked first

#### "ModuleNotFoundError: No module named 'src'"

**Cause**: Running from wrong directory or venv not activated

**Solution**:
```bash
# Ensure you're in the project directory
cd /path/to/mistralRAG

# Activate virtual environment
source mistralRAG/bin/activate
```

#### "Chunk preview shows garbled text"

**Cause**: PDF encoding issues or complex formatting

**Solution**:
- Try smaller chunk size: `--chunk-size 500`
- Some PDFs have extraction limitations

### Debug Mode

Enable verbose output by adding print statements:

```python
from src.rag import MistralRAG

rag = MistralRAG()
print(f"Initialized RAG with chunk_size={rag.chunk_size}")

chunks = rag.index_pdf("document.pdf")
print(f"Indexed {chunks} chunks")
```

---

## Project Structure

```
mistralRAG/
├── src/                        # Core RAG modules
│   ├── __init__.py             # Package initialization
│   ├── chunking.py             # Text extraction and chunking
│   ├── embeddings.py           # Mistral embedding generation
│   ├── vector_store.py         # FAISS index management
│   └── rag.py                  # Main RAG orchestration
│
├── CLI/                        # Command-line interface
│   └── main.py                 # Click-based CLI commands
│
├── app.py                      # Interactive Q&A application
├── requirements.txt            # Python dependencies
├── README.md                   # This documentation
├── .gitignore                  # Git ignore rules
│
└── mistralRAG/                 # Virtual environment (git-ignored)
    ├── bin/
    ├── lib/
    └── ...
```

### Module Responsibilities

| Module | Purpose | Dependencies |
|--------|---------|--------------|
| `chunking.py` | PDF text extraction, chunking with overlap | pypdf |
| `embeddings.py` | Mistral API client, embedding generation | mistralai |
| `vector_store.py` | FAISS index CRUD operations | faiss, numpy |
| `rag.py` | Orchestrates full RAG pipeline | All above |
| `CLI/main.py` | User-facing commands | click, requests |
| `app.py` | Interactive REPL | src.rag |

---

## Dependencies

### Core Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `mistralai` | >=0.4.0 | Mistral AI SDK for embeddings & completions |
| `pypdf` | >=4.0.0 | PDF text extraction |
| `numpy` | >=1.24.0 | Vector operations |
| `faiss-cpu` | >=1.7.0 | Vector similarity search |
| `click` | >=8.0.0 | CLI framework |
| `requests` | >=2.28.0 | HTTP client for URL validation |

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Verify Installation

```bash
python -c "
import mistralai
import pypdf
import numpy
import faiss
import click
import requests
print('All dependencies installed successfully!')
"
```

---

## Contributing

Contributions are welcome! Here's how you can help:

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Make your changes**
4. **Test thoroughly** with different PDFs
5. **Commit**: `git commit -m 'Add amazing feature'`
6. **Push**: `git push origin feature/amazing-feature`
7. **Open a Pull Request**

### Development Guidelines

- Follow PEP 8 style guidelines
- Add type hints to functions
- Include docstrings for public APIs
- Test with multiple PDF types
- Update documentation for new features

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

```
Copyright (c) 2026 mistralRAG

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Resources

- [Mistral AI Documentation](https://docs.mistral.ai/)
- [Mistral RAG Quickstart](https://docs.mistral.ai/capabilities/embeddings/rag_quickstart)
- [FAISS Documentation](https://faiss.ai/)
- [PyPDF Documentation](https://pypdf.readthedocs.io/)
- [Click Documentation](https://click.palletsprojects.com/)

---

## Support

For issues, questions, or feature requests, please:

1. Check existing [Issues](https://github.com/Aimaadd/mistralRAG/issues)
2. Create a new issue with detailed information
3. Include error messages and steps to reproduce

---

**Built with ❤️ using Mistral AI**
