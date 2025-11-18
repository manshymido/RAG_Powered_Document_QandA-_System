"""API routes for document management."""
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List
from app.models.database import Document, get_db
from app.models.schemas import DocumentUploadResponse, DocumentInfo
from app.services.document_processor import DocumentProcessor
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.utils.chunking import chunk_text_with_metadata
import os

router = APIRouter(prefix="/documents", tags=["documents"])

document_processor = DocumentProcessor()
embedding_service = EmbeddingService()
vector_store = VectorStore()


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and process a document.
    
    Supports PDF, TXT, and DOCX files.
    The document will be processed, chunked, embedded, and stored in the vector database.
    """
    # Validate file type
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in ['.pdf', '.txt', '.docx']:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type. Please upload PDF, TXT, or DOCX files."
        )
    
    try:
        # Read file content
        file_content = await file.read()
        
        # Save file
        file_path = document_processor.save_uploaded_file(file_content, file.filename)
        
        # Validate file
        if not document_processor.validate_file(file_path, file_ext):
            os.remove(file_path)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid file or file too large."
            )
        
        # Extract text
        text = document_processor.extract_text(file_path)
        
        if not text or len(text.strip()) == 0:
            os.remove(file_path)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not extract text from the document."
            )
        
        # Create document record
        document = Document(
            filename=file.filename,
            file_path=file_path,
            file_type=file_ext,
            file_size=len(file_content)
        )
        db.add(document)
        db.commit()
        db.refresh(document)
        
        # Chunk text
        chunks_data = chunk_text_with_metadata(
            text=text,
            document_id=document.id,
            filename=file.filename
        )
        
        if not chunks_data:
            db.delete(document)
            db.commit()
            os.remove(file_path)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to chunk document."
            )
        
        # Generate embeddings
        chunk_texts = [chunk['text'] for chunk in chunks_data]
        embeddings = embedding_service.generate_embeddings_batch(chunk_texts)
        
        # Store chunks and embeddings
        chunks_created = vector_store.add_document_chunks(
            db=db,
            document_id=document.id,
            chunks=chunks_data,
            embeddings=embeddings
        )
        
        return DocumentUploadResponse(
            document_id=document.id,
            filename=file.filename,
            message="Document uploaded and processed successfully.",
            chunks_created=chunks_created
        )
    
    except HTTPException:
        raise
    except Exception as e:
        # Cleanup on error
        if 'document' in locals():
            db.delete(document)
            db.commit()
        if 'file_path' in locals() and os.path.exists(file_path):
            os.remove(file_path)
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing document: {str(e)}"
        )


@router.get("", response_model=List[DocumentInfo])
async def list_documents(db: Session = Depends(get_db)):
    """
    List all uploaded documents.
    """
    documents = db.query(Document).order_by(Document.upload_date.desc()).all()
    return documents


@router.get("/{document_id}", response_model=DocumentInfo)
async def get_document(document_id: int, db: Session = Depends(get_db)):
    """
    Get information about a specific document.
    """
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found."
        )
    return document


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: int, db: Session = Depends(get_db)):
    """
    Delete a document and all its chunks.
    """
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found."
        )
    
    # Delete chunks
    vector_store.delete_document_chunks(db, document_id)
    
    # Delete file
    if os.path.exists(document.file_path):
        os.remove(document.file_path)
    
    # Delete document record
    db.delete(document)
    db.commit()
    
    return None

