import os
import shutil
from typing import List, Optional
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, Query
from pydantic import BaseModel
from .auth import get_api_key
from .logger import logger
from .src.config import Config
from .src.ingestion import PDFProcessor
from .src.vector_store import VectorStoreManager
from .src.retrieval import QAChainManager

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    global vector_store, qa_manager
    logger.info("Starting up FastAPI - Checking for existing documents...")
    try:
        from pathlib import Path
        existing_pdfs = [str(p) for p in Path(Config.UPLOADS_DIR).iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]
        if existing_pdfs:
             logger.info(f"Found {len(existing_pdfs)} existing PDF(s). Rebuilding knowledge base...")
             processor = PDFProcessor(chunk_size=Config.CHUNK_SIZE, chunk_overlap=Config.CHUNK_OVERLAP)
             file_hash = processor.get_file_hash(existing_pdfs)
             
             vs_manager = VectorStoreManager()
             cache_path = vs_manager.get_cache_path(file_hash)
             if os.path.exists(cache_path):
                 logger.info("Loading existing FAISS cache...")
                 vector_store = vs_manager.load_vector_store(cache_path)
             else:
                 logger.info("Computing embeddings for existing documents...")
                 all_chunks = processor.process_files(existing_pdfs)
                 vector_store = vs_manager.create_vector_store(all_chunks, file_hash=file_hash)
             
             qa_manager = QAChainManager(vector_store)
             logger.info("Knowledge base fully loaded and ready on startup.")
    except Exception as e:
        logger.error(f"Failed to auto-load documents on startup: {str(e)}")
    
    yield
    # Shutdown logic (if any)

app = FastAPI(
    title="Modular RAG API",
    description="SaaS-ready Retrieval Augmented Generation Backend",
    version="1.0.0",
    lifespan=lifespan
)

# --- Global State ---
vector_store = None
qa_manager = None
query_cache = {}

# Ensure Permanent Uploads Directory Exists
os.makedirs(Config.UPLOADS_DIR, exist_ok=True)
os.makedirs(Config.CACHE_DIR, exist_ok=True)

# --- Models ---
class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = Config.DEFAULT_TOP_K

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]

# --- Endpoints ---

@app.get("/")
def health_check():
    return {"status": "online", "message": "RAG API is running"}

@app.post("/upload", dependencies=[Depends(get_api_key)])
async def upload_documents(
    files: List[UploadFile] = File(...),
    chunk_size: int = Query(Config.CHUNK_SIZE),
    chunk_overlap: int = Query(Config.CHUNK_OVERLAP)
):
    """Uploads, validates, and merges documents into the vector store."""
    global vector_store, qa_manager
    
    # 1. File-type Guard
    valid_files = []
    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            logger.warning(f"Rejected invalid file type: {file.filename}")
            raise HTTPException(status_code=400, detail=f"File {file.filename} is not a PDF.")
        valid_files.append(file)
        
    logger.info(f"Received upload request for {len(valid_files)} valid PDFs.")
    
    saved_paths = []
    try:
        # Save to permanent storage instead of temporary cache
        for file in valid_files:
            path = os.path.join(Config.UPLOADS_DIR, file.filename)
            with open(path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            saved_paths.append(path)
            
        # 2. Ingestion
        processor = PDFProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        file_hash = processor.get_file_hash(saved_paths)
        
        # 3. Vector Store
        vs_manager = VectorStoreManager()
        all_chunks = processor.process_files(saved_paths)
        new_vector_store = vs_manager.create_vector_store(all_chunks, file_hash=file_hash)
        
        # Merge if exists
        if vector_store is not None:
            logger.info("Merging new documents into existing vector store.")
            vector_store.merge_from(new_vector_store)
        else:
            logger.info("Initializing fresh vector store.")
            vector_store = new_vector_store
            
        # Optional: Save merged FAISS to disk (skipping complex hashing logic for merge for simplicity)
        
        # 4. QA Engine Setup
        qa_manager = QAChainManager(vector_store)
        
        return {"message": "Success", "files_processed": len(valid_files), "hash": file_hash}
        
    except Exception as e:
        logger.error(f"Upload failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents", dependencies=[Depends(get_api_key)])
def list_documents():
    """Lists all permanently uploaded PDF files."""
    try:
        files = []
        for p in Path(Config.UPLOADS_DIR).iterdir():
            if p.is_file() and p.suffix.lower() == ".pdf":
                files.append({
                    "filename": p.name,
                    "size_bytes": p.stat().st_size
                })
        return sorted(files, key=lambda x: x["filename"])
    except Exception as e:
        logger.error(f"Failed to list documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse, dependencies=[Depends(get_api_key)])
async def query_knowledge_base(request: QueryRequest):
    """Query the RAG system with context-aware responses and caching."""
    global qa_manager, query_cache
    
    if not qa_manager:
        raise HTTPException(status_code=400, detail="Knowledge base not indexed. Please upload files first.")
        
    # Check cache first
    cache_key = request.question.strip().lower()
    if cache_key in query_cache:
        logger.info(f"Cache hit for query: {request.question}")
        return query_cache[cache_key]
        
    logger.info(f"Executing query: {request.question}")
    try:
        response = qa_manager.get_response(request.question, top_k=request.top_k)
        
        formatted_sources = []
        for doc in response["source_documents"]:
            formatted_sources.append({
                "content": doc.page_content,
                "metadata": doc.metadata
            })
            
        final_response = QueryResponse(
            answer=response["answer"],
            sources=formatted_sources
        )
        
        # Save to cache
        query_cache[cache_key] = final_response
        return final_response
        
    except Exception as e:
        logger.error(f"Query failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reset", dependencies=[Depends(get_api_key)])
async def reset_system():
    """Clears the knowledge base, cache, and uploaded files."""
    global vector_store, qa_manager, query_cache
    
    logger.info("Full system reset requested.")
    
    vector_store = None
    qa_manager = None
    query_cache = {}
    
    if os.path.exists(Config.UPLOADS_DIR):
        shutil.rmtree(Config.UPLOADS_DIR)
        os.makedirs(Config.UPLOADS_DIR, exist_ok=True)
        
    return {"message": "System reset successful"}
