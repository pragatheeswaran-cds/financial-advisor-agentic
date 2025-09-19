"""
Configuration settings for the Financial Advisor Agentic Backend
"""
from typing import Optional, List
from pydantic import BaseSettings, Field
from functools import lru_cache
import os


class Settings(BaseSettings):
    """Application settings with environment variable support"""
    
    # Database Configuration
    database_url: str = Field(
        default="postgresql://username:password@localhost:5432/financial_advisor",
        env="DATABASE_URL"
    )
    postgres_user: str = Field(default="username", env="POSTGRES_USER")
    postgres_password: str = Field(default="password", env="POSTGRES_PASSWORD")
    postgres_db: str = Field(default="financial_advisor", env="POSTGRES_DB")
    
    # LLM Configuration
    huggingface_api_token: Optional[str] = Field(default=None, env="HUGGINGFACE_API_TOKEN")
    default_llm_model: str = Field(default="microsoft/DialoGPT-medium", env="DEFAULT_LLM_MODEL")
    finbert_model: str = Field(default="ProsusAI/finbert", env="FINBERT_MODEL")
    llm_temperature: float = Field(default=0.7, env="LLM_TEMPERATURE")
    llm_top_p: float = Field(default=0.9, env="LLM_TOP_P")
    llm_top_k: int = Field(default=50, env="LLM_TOP_K")
    llm_max_tokens: int = Field(default=512, env="LLM_MAX_TOKENS")
    
    # Alpha Vantage API
    alpha_vantage_api_key: Optional[str] = Field(default=None, env="ALPHA_VANTAGE_API_KEY")
    
    # Vector Database Configuration
    chroma_persist_directory: str = Field(default="./backend/data/vector_db", env="CHROMA_PERSIST_DIRECTORY")
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", env="EMBEDDING_MODEL")
    
    # Agent Configuration
    agent_memory_size: int = Field(default=100, env="AGENT_MEMORY_SIZE")
    agent_max_iterations: int = Field(default=10, env="AGENT_MAX_ITERATIONS")
    agent_confidence_threshold: float = Field(default=0.8, env="AGENT_CONFIDENCE_THRESHOLD")
    
    # FastAPI Configuration
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    api_reload: bool = Field(default=True, env="API_RELOAD")
    
    # Streamlit Configuration
    streamlit_host: str = Field(default="0.0.0.0", env="STREAMLIT_HOST")
    streamlit_port: int = Field(default=8501, env="STREAMLIT_PORT")
    
    # Security
    secret_key: str = Field(default="your_secret_key_here", env="SECRET_KEY")
    algorithm: str = Field(default="HS256", env="ALGORITHM")
    access_token_expire_minutes: int = Field(default=30, env="ACCESS_TOKEN_EXPIRE_MINUTES")
    
    # Logging
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    log_file: str = Field(default="./logs/financial_advisor.log", env="LOG_FILE")
    
    # Stock Universe
    approved_stocks_file: str = Field(default="./backend/data/approved_stocks.json")
    
    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()


# Global settings instance
settings = get_settings()
