"""Text chunking utilities for document processing."""
from typing import List
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    # Fallback for older LangChain versions
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.config import settings


def chunk_text(text: str, chunk_size: int = None, chunk_overlap: int = None) -> List[str]:
    """
    Split text into chunks using recursive character splitting.
    
    Args:
        text: The text to chunk
        chunk_size: Size of each chunk (defaults to config value)
        chunk_overlap: Overlap between chunks (defaults to config value)
    
    Returns:
        List of text chunks
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = text_splitter.split_text(text)
    return chunks


def chunk_text_with_metadata(
    text: str,
    document_id: int,
    filename: str,
    chunk_size: int = None,
    chunk_overlap: int = None
) -> List[dict]:
    """
    Split text into chunks with metadata.
    
    Args:
        text: The text to chunk
        document_id: ID of the source document
        filename: Name of the source file
        chunk_size: Size of each chunk
        chunk_overlap: Overlap between chunks
    
    Returns:
        List of dictionaries with 'text' and 'metadata' keys
    """
    chunks = chunk_text(text, chunk_size, chunk_overlap)
    
    chunked_data = []
    for idx, chunk in enumerate(chunks):
        chunked_data.append({
            'text': chunk,
            'metadata': {
                'document_id': document_id,
                'filename': filename,
                'chunk_index': idx,
                'chunk_size': len(chunk)
            }
        })
    
    return chunked_data

