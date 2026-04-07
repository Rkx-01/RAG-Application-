# 📚 RAG - Chat with PDF

A production-ready Retrieval-Augmented Generation (RAG) application built with LangChain, FAISS, and Streamlit. This application allows you to upload PDF documents and have a conversational interaction with their content.

## 🚀 Features
- **Clean Modular Code**: Logic is separated into ingestion, retrieval, and UI components.
- **FAISS Vector DB**: High-performance local vector similarity search.
- **OpenAI Embeddings**: Uses `text-embedding-3-small` for efficient indexing.
- **Streamlit Interface**: Professional, interactive chat interface.
- **Chat History**: Maintains conversation context for multi-turn dialogues.
- **Source Attribution**: Highlights the specific document parts used for each answer.

## 🛠️ Setup Instructions

### 1. Prerequisites
- Python 3.9 or higher.
- An OpenAI API Key.

### 2. Installation
Clone the repository and install the dependencies:
```bash
pip install -r requirements.txt
```

### 3. Configuration
Create a `.env` file from the provided template:
```bash
cp .env.example .env
```
Open `.env` and add your `OPENAI_API_KEY`. Alternatively, you can enter your API key directly in the Streamlit sidebar.

### 4. Running the Application
Start the Streamlit server:
```bash
streamlit run app.py
```

## 📂 Project Structure
- `app.py`: Streamlit frontend and UI state management.
- `src/`: Core logic directory.
  - `ingestion.py`: PDF processing, chunking, and FAISS indexing.
  - `retrieval.py`: LangChain retrieval chain setup.
  - `config.py`: Centralized configuration.
- `requirements.txt`: Project dependencies.

## 📝 Best Practices Followed
- **Separation of Concerns**: UI is decoupled from RAG logic.
- **Type Hinting**: Used throughout the code for better maintainability.
- **Configurability**: Model names and parameters are easily adjustable via `config.py`.
- **Resource Management**: Temporary files are handled and cleaned up.
