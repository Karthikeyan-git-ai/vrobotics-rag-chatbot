"""
============================================
rag_pipeline.py - RAG Pipeline with Smart Fallback
============================================
This module implements the core RAG (Retrieval Augmented Generation) logic:

1. Loads the FAISS vector database
2. Retrieves relevant documents for a user query
3. Checks similarity scores against a threshold
4. If relevant docs found → generates answer ONLY from context (RAG)
5. If NOT relevant → falls back to LLM general knowledge

Uses:
- Ollama (llama3.1:8b) as the LLM
- FAISS as the vector store
- sentence-transformers for embeddings
- LangChain for orchestration
"""

import os
from langchain_community.vectorstores import FAISS
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from prompts import RAG_PROMPT_TEMPLATE, FALLBACK_PROMPT_TEMPLATE


# ============================================
# CONFIGURATION
# ============================================

# Path to the FAISS vector database (created by ingest.py)
VECTOR_DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "faiss_index")

# Embedding model (must match the one used in ingest.py)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Ollama LLM settings
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_BASE_URL = "http://localhost:11434"

# Retrieval settings
TOP_K = 5                       # Number of documents to retrieve
SIMILARITY_THRESHOLD = 0.35     # Minimum similarity score (0-1)
                                # FAISS L2 distance: lower distance = more similar
                                # We convert to similarity: 1 / (1 + distance)
                                # 0.35 is a balanced threshold

# LLM parameters for factual responses
LLM_TEMPERATURE = 0.3    # Low temperature = more factual, less creative
LLM_TOP_P = 0.9          # Nucleus sampling parameter


# ============================================
# RAG PIPELINE CLASS
# ============================================

class RAGPipeline:
    """
    The main RAG pipeline that handles:
    - Loading the vector database
    - Retrieving relevant documents
    - Generating responses with RAG or fallback
    - Streaming responses for real-time output
    """

    def __init__(self):
        """
        Initialize the RAG pipeline.
        Loads the vector store, LLM, and creates prompt chains.
        """
        print("[RAG] Initializing RAG Pipeline...")

        # --- Detect GPU for embeddings ---
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[RAG] Embedding device: {device}")

        # --- Load Embedding Model ---
        print("[RAG] Loading embedding model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": device},
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": 64 if device == "cuda" else 32
            }
        )

        # --- Load FAISS Vector Store ---
        print("[RAG] Loading FAISS vector store...")
        if not os.path.exists(VECTOR_DB_DIR):
            raise FileNotFoundError(
                f"Vector database not found at {VECTOR_DB_DIR}!\n"
                "Please run 'python ingest.py' first to build the knowledge base."
            )

        self.vector_store = FAISS.load_local(
            VECTOR_DB_DIR,
            self.embeddings,
            allow_dangerous_deserialization=True  # Required for FAISS deserialization
        )

        # --- Initialize Ollama LLM ---
        print("[RAG] Connecting to Ollama LLM...")
        self.llm = OllamaLLM(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P,
        )

        # --- Create Prompt Templates ---
        self.rag_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=RAG_PROMPT_TEMPLATE
        )

        self.fallback_prompt = PromptTemplate(
            input_variables=["question"],
            template=FALLBACK_PROMPT_TEMPLATE
        )

        # --- Create Chains using modern pipe operator (LLMChain is deprecated) ---
        self.rag_chain = self.rag_prompt | self.llm
        self.fallback_chain = self.fallback_prompt | self.llm

        print("[RAG] ✅ Pipeline initialized successfully!\n")

    def retrieve_documents(self, query):
        """
        Retrieve relevant documents from the vector store.

        Args:
            query: The user's question

        Returns:
            tuple: (documents, scores, is_relevant)
            - documents: list of retrieved document texts
            - scores: list of similarity scores (0-1, higher = more similar)
            - is_relevant: True if documents meet the similarity threshold
        """
        # Use similarity_search_with_score to get both docs and distances
        results = self.vector_store.similarity_search_with_score(query, k=TOP_K)

        if not results:
            return [], [], False

        documents = []
        scores = []

        for doc, distance in results:
            # Convert FAISS L2 distance to similarity score (0-1)
            # Lower distance = more similar
            similarity = 1 / (1 + distance)
            documents.append(doc.page_content)
            scores.append(similarity)

        # Check if the best score meets our threshold
        best_score = max(scores) if scores else 0
        is_relevant = best_score >= SIMILARITY_THRESHOLD

        # Debug logging
        print(f"[RAG] Query: {query[:60]}...")
        print(f"[RAG] Best similarity score: {best_score:.4f} (threshold: {SIMILARITY_THRESHOLD})")
        print(f"[RAG] Using {'RAG' if is_relevant else 'FALLBACK'} path")

        return documents, scores, is_relevant

    def generate_response(self, query):
        """
        Generate a COMPLETE response for the user's query (non-streaming).

        Args:
            query: The user's question

        Returns:
            dict with:
            - 'answer': The generated response text
            - 'source': 'website' or 'general_knowledge'
            - 'documents': Retrieved documents (if any)
            - 'scores': Similarity scores
            - 'is_relevant': Whether RAG was used
        """
        # Step 1: Retrieve relevant documents
        documents, scores, is_relevant = self.retrieve_documents(query)

        if is_relevant and documents:
            # ============================
            # RAG PATH: Answer from website content
            # ============================
            context = "\n\n---\n\n".join(documents)

            response = self.rag_chain.invoke({
                "context": context,
                "question": query
            })

            return {
                "answer": response,
                "source": "website",
                "documents": documents,
                "scores": scores,
                "is_relevant": True
            }

        else:
            # ============================
            # FALLBACK PATH: Use LLM general knowledge
            # ============================
            response = self.fallback_chain.invoke({
                "question": query
            })

            return {
                "answer": response,
                "source": "general_knowledge",
                "documents": documents,
                "scores": scores,
                "is_relevant": False
            }

    def generate_response_stream(self, query):
        """
        Generate a STREAMING response for the user's query.
        Yields chunks of text as they are generated by Ollama.

        Args:
            query: The user's question

        Yields:
            dict with either:
            - {"type": "metadata", "source": ..., ...} (first yield)
            - {"type": "token", "token": "..."} (subsequent yields)
        """
        # Step 1: Retrieve relevant documents
        documents, scores, is_relevant = self.retrieve_documents(query)

        if is_relevant and documents:
            # RAG PATH
            context = "\n\n---\n\n".join(documents)
            prompt_text = self.rag_prompt.format(context=context, question=query)
            source = "website"
        else:
            # FALLBACK PATH
            prompt_text = self.fallback_prompt.format(question=query)
            source = "general_knowledge"

        # Yield metadata first (tells the UI which source was used)
        yield {
            "type": "metadata",
            "source": source,
            "documents": documents,
            "scores": scores,
            "is_relevant": is_relevant
        }

        # Stream the LLM response token-by-token
        for chunk in self.llm.stream(prompt_text):
            yield {
                "type": "token",
                "token": chunk
            }


# ============================================
# STANDALONE TEST
# ============================================

def test_pipeline():
    """
    Test the RAG pipeline with sample questions.
    Run this to verify everything works correctly.

    Usage: python rag_pipeline.py
    """
    print("=" * 60)
    print("  🧪 TESTING RAG PIPELINE")
    print("=" * 60)

    pipeline = RAGPipeline()

    # Test questions — mix of website-specific and general
    test_questions = [
        "What is RoboticBell?",
        "What products does RoboticBell offer?",
        "What is the RoboticBell Ultimate?",
        "How does the birthday wisher feature work?",
        "What is microlearning?",
        "How much money can schools save with RoboticBell?",
        "How to contact V ROBOTICS?",
        "What is the weather today?",  # Should trigger fallback
    ]

    for question in test_questions:
        print(f"\n{'='*50}")
        print(f"❓ Q: {question}")
        print(f"{'='*50}")

        result = pipeline.generate_response(question)

        print(f"📌 Source: {result['source']}")
        print(f"✅ Relevant: {result['is_relevant']}")
        if result['scores']:
            print(f"📊 Best Score: {max(result['scores']):.4f}")
        print(f"\n💬 A: {result['answer'][:300]}...")

    print("\n" + "=" * 60)
    print("  ✅ ALL TESTS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    test_pipeline()
