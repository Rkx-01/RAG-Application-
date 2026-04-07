from typing import List, Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from .config import Config

class QAChainManager:
    """Manages the Conversational Retrieval Chain with strict hallucination prevention."""
    
    def __init__(self, vector_store: FAISS, api_key: str = None):
        self.vector_store = vector_store
        self.api_key = api_key or Config.GEMINI_API_KEY
        
        # 1. Initialize LLM (Gemini with streaming)
        self.llm = ChatGoogleGenerativeAI(
            model=Config.LLM_MODEL_NAME,
            temperature=0, # Higher accuracy with lower temperature
            google_api_key=self.api_key,
        )
        
        # 2. Initialize Memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
        
        # 3. Create Custom Prompt for Hallucination Prevention
        self.qa_prompt = PromptTemplate(
            template=Config.STRICT_RAG_PROMPT,
            input_variables=["context", "question"]
        )

    def get_conversational_chain(self, top_k: int = Config.DEFAULT_TOP_K) -> ConversationalRetrievalChain:
        """Creates a ConversationalRetrievalChain with custom strict prompting and similarity threshold."""
        retriever = self.vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": top_k,
                "score_threshold": 0.5
            }
        )
        
        return ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=self.memory,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": self.qa_prompt}, # Inject strict prompt
            verbose=False
        )

    def get_response(self, question: str, top_k: int = Config.DEFAULT_TOP_K) -> Dict[str, Any]:
        """Executes the conversational chain and returns a structured response with sources."""
        chain = self.get_conversational_chain(top_k=top_k)
        
        # Invoke the chain
        response = chain.invoke({"question": question})
        
        # Format the result
        result = {
            "answer": response["answer"],
            "source_documents": response.get("source_documents", [])
        }
        
        return result

    def clear_memory(self):
        """Resets the conversation history."""
        self.memory.clear()
