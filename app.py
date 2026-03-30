"""Main application entry point for mistralRAG."""

import os
from src.rag import MistralRAG


def main():
    """Run the mistralRAG interactive session."""
    
    # Initialize RAG system
    rag = MistralRAG(
        chunk_size=1000,
        chunk_overlap=200
    )
    
    print("=" * 50)
    print("mistralRAG - PDF Document Q&A")
    print("=" * 50)
    
    # Index the test PDF
    if os.path.exists("test.pdf"):
        print("\nIndexing test.pdf...")
        chunks = rag.index_pdf("test.pdf")
        print(f"Indexed {chunks} chunks from test.pdf")
    else:
        print("\nNo test.pdf found. Please provide a PDF to index.")
        return
    
    # Interactive query loop
    print("\nEnter your questions below (type 'quit' to exit):\n")
    
    while True:
        try:
            question = input("> ").strip()
            
            if not question:
                continue
            
            if question.lower() in ('quit', 'exit', 'q'):
                print("Goodbye!")
                break
            
            # Query the RAG system
            response = rag.query(question, top_k=3)
            
            print("\n" + response.answer)
            
            if response.sources:
                print(f"\n[Sources: {len(response.sources)} chunks referenced]")
            
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
