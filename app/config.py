"""Configuration management for the RAG Document Q&A System."""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # OpenAI Configuration
    openai_api_key: str
    openai_model: str = "gpt-3.5-turbo"
    embedding_model: str = "text-embedding-ada-002"
    
    # Database Configuration
    database_url: str
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"
    postgres_db: str = "rag_db"
    
    # Application Configuration
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_document_size_mb: int = 10
    upload_dir: str = "./app/uploads"
    
    # Optional: Google Gemini
    google_api_key: Optional[str] = None
    gemini_model: Optional[str] = "gemini-pro"
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()

