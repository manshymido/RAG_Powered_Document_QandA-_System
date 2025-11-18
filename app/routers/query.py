"""API routes for querying documents."""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.models.database import get_db
from app.models.schemas import QueryRequest, QueryResponse
from app.services.rag_service import RAGService

router = APIRouter(prefix="/query", tags=["query"])

rag_service = RAGService()


@router.post("", response_model=QueryResponse)
async def query_documents(
    request: QueryRequest,
    db: Session = Depends(get_db)
):
    """
    Query documents using natural language.
    
    The system will:
    1. Convert your query to an embedding
    2. Find the most relevant document chunks
    3. Generate an answer using AI based on the retrieved context
    """
    if not request.query or len(request.query.strip()) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty."
        )
    
    try:
        # Perform RAG query
        result = rag_service.query(
            db=db,
            query=request.query,
            top_k=request.top_k,
            document_ids=request.document_ids
        )
        
        return QueryResponse(
            answer=result['answer'],
            sources=result['sources'],
            query=request.query
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )

