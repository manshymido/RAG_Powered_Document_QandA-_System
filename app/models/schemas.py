"""Pydantic schemas for API request/response models."""
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class DocumentUploadResponse(BaseModel):
    """Response model for document upload."""
    document_id: int
    filename: str
    message: str
    chunks_created: int


class DocumentInfo(BaseModel):
    """Document information model."""
    id: int
    filename: str
    file_type: str
    upload_date: datetime
    file_size: int
    total_chunks: int
    
    class Config:
        from_attributes = True


class QueryRequest(BaseModel):
    """Request model for document query."""
    query: str = Field(..., description="The natural language query")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of relevant chunks to retrieve")
    document_ids: Optional[List[int]] = Field(default=None, description="Optional filter by document IDs")


class QueryResponse(BaseModel):
    """Response model for document query."""
    answer: str
    sources: List[dict] = Field(..., description="Source chunks used for the answer")
    query: str


class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    database: str
    version: str = "1.0.0"

