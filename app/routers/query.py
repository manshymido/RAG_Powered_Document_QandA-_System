"""API routes for querying documents."""
import logging
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.models.database import get_db
from app.models.schemas import QueryRequest, QueryResponse
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["query"])

# Lazy initialization - create instance on first use
_rag_service = None
_last_model_name = None

def get_rag_service():
    """Get or create RAG service instance."""
    global _rag_service, _last_model_name
    from app.config import settings
    
    # Always check current model name and reinitialize if changed
    current_model = settings.gemini_model
    if _rag_service is None or _last_model_name != current_model:
        # Clear old instance
        _rag_service = None
        # Create new instance with current model
        _rag_service = RAGService()
        _last_model_name = current_model
    return _rag_service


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
        # Get RAG service instance
        rag_service = get_rag_service()
        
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

