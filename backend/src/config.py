import os
from dotenv import load_dotenv

# Load environment variables from .env file if it exists, overriding any existing system/shell vars
load_dotenv(override=True)

class Config:
    """Centralized configuration for the RAG application."""
    
    # API Keys
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    API_KEY = os.getenv("API_KEY", "default_secret_key")
    
    # Model Configuration
    # You can easily swap these for other models supported by LangChain
    LLM_MODEL_NAME = "models/gemini-flash-latest"
    EMBEDDING_MODEL_NAME = "models/gemini-embedding-001"
    
    # Retrieval Configuration
    DEFAULT_TOP_K = 5
    
    # Vector Database Configuration
    FAISS_INDEX_PATH = "faiss_index"
    CACHE_DIR = ".cache"
    UPLOADS_DIR = "storage/uploads"
    
    # Text Splitting Configuration
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    
    # Prompt Configuration
    STRICT_RAG_PROMPT = """
    Use the following pieces of context to answer the user's question. 
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    Answer strictly based on the provided context only.
    
    Context: {context}
    Question: {question}
    
    Answer:"""
    
    @classmethod
    def validate(cls):
        """Validates that essential configuration is present."""
        if not cls.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not set. Please provide it in the sidebar or .env file.")
