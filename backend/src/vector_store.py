import os
from typing import List, Optional
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from .config import Config

class VectorStoreManager:
    """Manages embeddings and vector store indexing with local caching support."""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or Config.GEMINI_API_KEY
        self.embeddings = GoogleGenerativeAIEmbeddings(
            google_api_key=self.api_key,
            model=Config.EMBEDDING_MODEL_NAME
        )
        
        # Ensure cache directory exists
        if not os.path.exists(Config.CACHE_DIR):
            os.makedirs(Config.CACHE_DIR)

    def get_cache_path(self, file_hash: str) -> str:
        """Determines the specific cache path for a file based on its hash."""
        return os.path.join(Config.CACHE_DIR, f"faiss_{file_hash}")

    def create_vector_store(self, chunks: List[Document], file_hash: Optional[str] = None) -> FAISS:
        """
        Converts document chunks into embeddings and stores them in FAISS.
        If file_hash is provided, it checks the cache first.
        """
        if not chunks:
            raise ValueError("No chunks provided to create vector store.")
            
        # Check cache if file_hash is provided
        if file_hash:
            cache_path = self.get_cache_path(file_hash)
            if os.path.exists(cache_path):
                return self.load_vector_store(cache_path)

        # Otherwise, create from documents
        vector_store = FAISS.from_documents(chunks, self.embeddings)
        
        # Save to cache if file_hash was provided
        if file_hash:
            self.save_vector_store(vector_store, self.get_cache_path(file_hash))
            
        return vector_store

    def save_vector_store(self, vector_store: FAISS, path: str = Config.FAISS_INDEX_PATH):
        """Persists the FAISS index to the specified path."""
        vector_store.save_local(path)

    def load_vector_store(self, path: str = Config.FAISS_INDEX_PATH) -> FAISS:
        """Loads a FAISS index from the specified path."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"FAISS index not found at {path}")
            
        return FAISS.load_local(
            path, 
            self.embeddings, 
            allow_dangerous_deserialization=True
        )
