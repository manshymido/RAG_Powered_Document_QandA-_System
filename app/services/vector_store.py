"""Vector store service for managing document embeddings in pgvector."""
from typing import List, Dict, Optional
from sqlalchemy.orm import Session
from sqlalchemy import text
from app.models.database import DocumentChunk, Document
from app.services.embedding_service import EmbeddingService


class VectorStore:
    """Service for vector database operations."""
    
    def __init__(self):
        self.embedding_service = EmbeddingService()
    
    def add_document_chunks(
        self,
        db: Session,
        document_id: int,
        chunks: List[Dict],
        embeddings: List[List[float]]
    ) -> int:
        """
        Add document chunks with embeddings to the vector store.
        
        Args:
            db: Database session
            document_id: ID of the source document
            chunks: List of chunk dictionaries with 'text' and 'metadata'
            embeddings: List of embedding vectors
        
        Returns:
            Number of chunks added
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")
        
        chunk_count = 0
        for chunk, embedding in zip(chunks, embeddings):
            chunk_obj = DocumentChunk(
                document_id=document_id,
                chunk_text=chunk['text'],
                chunk_index=chunk['metadata']['chunk_index'],
                embedding=embedding,
                metadata=str(chunk['metadata'])
            )
            db.add(chunk_obj)
            chunk_count += 1
        
        # Update document chunk count
        document = db.query(Document).filter(Document.id == document_id).first()
        if document:
            document.total_chunks = chunk_count
        
        db.commit()
        return chunk_count
    
    def similarity_search(
        self,
        db: Session,
        query_embedding: List[float],
        top_k: int = 3,
        document_ids: Optional[List[int]] = None
    ) -> List[Dict]:
        """
        Perform similarity search to find relevant document chunks.
        
        Args:
            db: Database session
            query_embedding: Embedding vector of the query
            top_k: Number of results to return
            document_ids: Optional filter by document IDs
        
        Returns:
            List of relevant chunks with metadata
        """
        # Build the query
        if document_ids:
            filter_clause = "WHERE document_id = ANY(:doc_ids)"
            params = {"doc_ids": document_ids, "top_k": top_k}
        else:
            filter_clause = ""
            params = {"top_k": top_k}
        
        # Use cosine similarity (1 - cosine_distance)
        query = text(f"""
            SELECT 
                id,
                document_id,
                chunk_text,
                chunk_index,
                metadata,
                1 - (embedding <=> :query_vector::vector) as similarity
            FROM document_chunks
            {filter_clause}
            ORDER BY embedding <=> :query_vector::vector
            LIMIT :top_k
        """)
        
        params["query_vector"] = str(query_embedding)
        
        results = db.execute(query, params).fetchall()
        
        chunks = []
        for row in results:
            chunks.append({
                'id': row[0],
                'document_id': row[1],
                'text': row[2],
                'chunk_index': row[3],
                'metadata': row[4],
                'similarity': float(row[5])
            })
        
        return chunks
    
    def get_document_chunks(
        self,
        db: Session,
        document_id: int
    ) -> List[DocumentChunk]:
        """
        Get all chunks for a specific document.
        
        Args:
            db: Database session
            document_id: ID of the document
        
        Returns:
            List of document chunks
        """
        return db.query(DocumentChunk).filter(
            DocumentChunk.document_id == document_id
        ).order_by(DocumentChunk.chunk_index).all()
    
    def delete_document_chunks(
        self,
        db: Session,
        document_id: int
    ) -> int:
        """
        Delete all chunks for a specific document.
        
        Args:
            db: Database session
            document_id: ID of the document
        
        Returns:
            Number of chunks deleted
        """
        deleted = db.query(DocumentChunk).filter(
            DocumentChunk.document_id == document_id
        ).delete()
        db.commit()
        return deleted

