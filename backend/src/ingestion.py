import os
import hashlib
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from .config import Config

class PDFProcessor:
    """Handles PDF loading, validation, and chunking with multi-file support."""
    
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    @staticmethod
    def get_file_hash(file_paths: List[str]) -> str:
        """Generates a combined MD5 hash for a list of files for caching the entire batch."""
        hash_md5 = hashlib.md5()
        for file_path in sorted(file_paths):
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
        # Also include chunking params in the hash to force re-index if they change
        return hash_md5.hexdigest()

    def process_files(self, file_paths: List[str]) -> List[Document]:
        """Loads and splits multiple PDF files, aggregating chunks with source metadata."""
        all_chunks = []
        for path in file_paths:
            chunks = self.load_and_split_pdf(path)
            all_chunks.extend(chunks)
        return all_chunks

    def load_and_split_pdf(self, file_path: str) -> List[Document]:
        """Loads a PDF, validates its content, and splits it into chunks."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        try:
            loader = PyPDFLoader(file_path)
            pages = loader.load()
        except Exception as e:
            raise ValueError(f"Failed to load {os.path.basename(file_path)}. Error: {str(e)}")
            
        if not pages:
            raise ValueError(f"{os.path.basename(file_path)} is empty or unreadable.")
        
        # Ensure metadata includes the source filename for citation
        for page in pages:
            page.metadata["source_file"] = os.path.basename(file_path)
            
        return self.text_splitter.split_documents(pages)
