"""Configuration management for the RAG Document Q&A System."""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Google Gemini Configuration
    google_api_key: str
    gemini_model: str = "gemini-2.5-flash"
    embedding_model: str = "models/text-embedding-004"
    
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
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()

