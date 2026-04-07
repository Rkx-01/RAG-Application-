import os
import streamlit as st
import requests
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---
# In production, this would be an environment variable
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "default_secret_key")

# --- Page Configuration ---
st.set_page_config(
    page_title="RAG - SaaS Portal",
    page_icon="🤖",
    layout="wide"
)

# --- Helper Functions ---
def get_headers():
    return {"X-API-KEY": API_KEY}

def check_backend_status():
    try:
        response = requests.get(f"{BACKEND_URL}/")
        return response.status_code == 200
    except:
        return False

# --- Sidebar ---
with st.sidebar:
    st.title("🌐 SaaS Control Center")
    st.write("---")
    
    # Check Connectivity
    if check_backend_status():
        st.success("🟢 Backend Connected")
    else:
        st.error("🔴 Backend Unavailable")
        st.stop()
        
    # Multi-File Upload
    uploaded_files = st.file_uploader("Upload Documents (PDF)", type="pdf", accept_multiple_files=True)
    
    # RAG Tuning
    st.write("---")
    chunk_size = st.slider("Chunk Size", 200, 2000, 500, 100)
    chunk_overlap = st.slider("Chunk Overlap", 0, 500, 50, 10)
    top_k = st.slider("Top-K Retrieval", 1, 10, 5)
    
    # Index Documents Button
    if st.button("🚀 Index Documents", use_container_width=True) and uploaded_files:
        with st.status("Uploading and Indexing...", expanded=True) as status:
            try:
                # Prepare multipart/form-data
                files = [("files", (f.name, f.getvalue(), "application/pdf")) for f in uploaded_files]
                
                # Call Backend /upload
                params = {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}
                response = requests.post(f"{BACKEND_URL}/upload", files=files, params=params, headers=get_headers())
                
                if response.status_code == 200:
                    status.update(label="✅ Indexing Complete!", state="complete", expanded=False)
                    st.balloons()
                else:
                    status.update(label="❌ Upload Failed", state="error")
                    st.error(f"API Error: {response.json().get('detail', 'Unknown error')}")
            except Exception as e:
                status.update(label="❌ Connection Error", state="error")
                st.error(f"Could not reach API: {str(e)}")

    st.write("---")
    
    # 📑 Indexed Documents View
    if check_backend_status():
        with st.expander("📑 Indexed Documents", expanded=False):
            try:
                docs_res = requests.get(f"{BACKEND_URL}/documents", headers=get_headers())
                if docs_res.status_code == 200:
                    docs = docs_res.json()
                    if docs:
                        for doc in docs:
                            size_kb = doc['size_bytes'] / 1024
                            st.markdown(f"- **{doc['filename']}** ({size_kb:.1f} KB)")
                    else:
                        st.info("No documents indexed yet.")
            except:
                st.warning("Failed to load documents.")
                
    st.write("---")
    if st.button("🗑️ Full System Reset", use_container_width=True):
        try:
            response = requests.post(f"{BACKEND_URL}/reset", headers=get_headers())
            if response.status_code == 200:
                if "messages" in st.session_state:
                    st.session_state.messages = []
                st.success("Knowledge base cleared!")
                st.rerun()
            else:
                st.error("Reset failed.")
        except Exception as e:
            st.error(f"Error: {str(e)}")

# --- Main Interaction ---
st.header("💬 SaaS AI Assistant")
st.markdown("*Your enterprise-ready, context-aware researcher.*")

# Render Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User Input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add to UI history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
        
    # Call Backend /query
    with st.chat_message("assistant"):
        with st.spinner("AI is thinking..."):
            try:
                payload = {"question": prompt, "top_k": top_k}
                response = requests.post(f"{BACKEND_URL}/query", json=payload, headers=get_headers())
                
                if response.status_code == 200:
                    data = response.json()
                    answer = data["answer"]
                    sources = data["sources"]
                    
                    st.write(answer)
                    
                    # Store AI message
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    
                    # Sources
                    if sources:
                        with st.expander("📚 Data Evidence"):
                            for i, src in enumerate(sources):
                                meta = src["metadata"]
                                st.markdown(f"**[{i+1}] {meta.get('source_file', 'Fragment')} (Page {meta.get('page', 'N/A')})**")
                                st.write(src["content"])
                else:
                    error_detail = response.json().get("detail", "Error processing query")
                    st.error(f"API Error: {error_detail}")
                    
            except Exception as e:
                st.error(f"Connection error to backend: {str(e)}")
