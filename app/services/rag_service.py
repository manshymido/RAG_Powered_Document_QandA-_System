"""RAG service for retrieval-augmented generation."""
import logging
from typing import List, Dict, Optional
from sqlalchemy.orm import Session
import google.generativeai as genai

from app.services.vector_store import VectorStore
from app.services.embedding_service import EmbeddingService
from app.config import settings

logger = logging.getLogger(__name__)


class RAGService:
    """Service for RAG pipeline implementation."""
    
    def __init__(self):
        self.vector_store = VectorStore()
        self.embedding_service = EmbeddingService()
        
        # Configure Google Generative AI
        try:
            genai.configure(api_key=settings.google_api_key)
            # Try different model name formats
            model_name = settings.gemini_model
            
            # Remove 'models/' prefix if present
            if model_name.startswith('models/'):
                model_name = model_name.replace('models/', '')
            
            # Try to create the model - GenerativeModel will handle the prefix
            try:
                self.model = genai.GenerativeModel(model_name)
            except Exception as e1:
                # If that fails, try with 'models/' prefix explicitly
                try:
                    self.model = genai.GenerativeModel(f"models/{model_name}")
                except Exception as e2:
                    # Last resort: try 'gemini-pro' as fallback
                    try:
                        logger.warning(f"Model {model_name} not found, trying gemini-pro as fallback")
                        self.model = genai.GenerativeModel("gemini-pro")
                    except Exception as e3:
                        raise ValueError(f"Failed to initialize Gemini model. Tried: {model_name}, models/{model_name}, gemini-pro. Errors: {str(e1)}, {str(e2)}, {str(e3)}")
        except Exception as e:
            raise ValueError(f"Failed to initialize Gemini model: {str(e)}. Please check your GOOGLE_API_KEY and GEMINI_MODEL in .env file.")
        
        # RAG prompt template
        self.system_prompt = """You are a helpful assistant that answers questions based on the provided context documents.
Use only the information from the context to answer the question. If the answer cannot be found in the context,
say "I don't have enough information to answer this question based on the provided documents."

Context:
{context}

Question: {question}

Answer:"""
    
    def retrieve_context(
        self,
        db: Session,
        query: str,
        top_k: int = 3,
        document_ids: Optional[List[int]] = None
    ) -> List[Dict]:
        """
        Retrieve relevant context chunks for a query.
        
        Args:
            db: Database session
            query: User query
            top_k: Number of chunks to retrieve
            document_ids: Optional filter by document IDs
        
        Returns:
            List of relevant chunks
        """
        # Generate query embedding
        query_embedding = self.embedding_service.generate_embedding(query)
        
        # Perform similarity search
        relevant_chunks = self.vector_store.similarity_search(
            db=db,
            query_embedding=query_embedding,
            top_k=top_k,
            document_ids=document_ids
        )
        
        return relevant_chunks
    
    def generate_answer(
        self,
        query: str,
        context_chunks: List[Dict]
    ) -> str:
        """
        Generate answer using Gemini LLM with retrieved context.
        
        Args:
            query: User query
            context_chunks: Retrieved relevant chunks
        
        Returns:
            Generated answer
        """
        # Format context from chunks
        context_text = "\n\n".join([
            f"[Document {chunk['document_id']}, Chunk {chunk['chunk_index']}]:\n{chunk['text']}"
            for chunk in context_chunks
        ])
        
        # Create prompt
        prompt = self.system_prompt.format(
            context=context_text,
            question=query
        )
        
        # Generate response using Gemini
        response = self.model.generate_content(prompt)
        return response.text
    
    def query(
        self,
        db: Session,
        query: str,
        top_k: int = 3,
        document_ids: Optional[List[int]] = None
    ) -> Dict:
        """
        Complete RAG pipeline: retrieve context and generate answer.
        
        Args:
            db: Database session
            query: User query
            top_k: Number of chunks to retrieve
            document_ids: Optional filter by document IDs
        
        Returns:
            Dictionary with answer and sources
        """
        # Retrieve relevant context
        context_chunks = self.retrieve_context(
            db=db,
            query=query,
            top_k=top_k,
            document_ids=document_ids
        )
        
        if not context_chunks:
            return {
                'answer': "I couldn't find any relevant information in the documents to answer your question.",
                'sources': []
            }
        
        # Generate answer
        answer = self.generate_answer(query, context_chunks)
        
        # Format sources
        sources = [
            {
                'document_id': chunk['document_id'],
                'chunk_index': chunk['chunk_index'],
                'text': chunk['text'][:200] + "..." if len(chunk['text']) > 200 else chunk['text'],
                'similarity': chunk['similarity']
            }
            for chunk in context_chunks
        ]
        
        return {
            'answer': answer,
            'sources': sources
        }

