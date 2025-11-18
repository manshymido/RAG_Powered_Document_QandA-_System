"""Embedding service for generating vector embeddings from text."""
import logging
from typing import List
import google.generativeai as genai
from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating text embeddings using Google Gemini."""
    
    def __init__(self):
        genai.configure(api_key=settings.google_api_key)
        # Ensure model name has 'models/' prefix
        model_name = settings.embedding_model
        if not model_name.startswith('models/') and not model_name.startswith('tunedModels/'):
            model_name = f"models/{model_name}"
        self.model = model_name
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text using Google Gemini.
        
        Args:
            text: Text to embed
        
        Returns:
            Embedding vector as list of floats
        """
        try:
            result = genai.embed_content(
                model=self.model,
                content=text
            )
            return result['embedding']
        except Exception as e:
            raise ValueError(f"Failed to generate embedding: {str(e)}")
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batch.
        
        Args:
            texts: List of texts to embed
        
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        try:
            embeddings = []
            for i, text in enumerate(texts):
                if not text or not text.strip():
                    # Skip empty texts but add a zero vector
                    embeddings.append([0.0] * 768)
                    continue
                    
                result = genai.embed_content(
                    model=self.model,
                    content=text
                )
                
                if 'embedding' not in result:
                    raise ValueError(f"No embedding in result for chunk {i+1}")
                    
                embeddings.append(result['embedding'])
                
            return embeddings
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {str(e)}", exc_info=True)
            raise ValueError(f"Failed to generate embeddings: {str(e)}")

