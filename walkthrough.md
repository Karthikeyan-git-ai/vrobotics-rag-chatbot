# 🤖 RoboticBell™ Website RAG Chatbot — Complete Walkthrough

## Overview

A fully working, production-ready website chatbot that:
- ✅ Answers questions from the [RoboticBell website](https://roboticbell.vrobotics.in/) first (RAG)
- ✅ Falls back to Llama 3.1 general knowledge intelligently
- ✅ Shows source attribution ("From Website" / "General Knowledge" badges)
- ✅ Has a clean, modern UI with robot avatar, thinking animation, and streaming responses
- ✅ Runs 100% locally using Ollama

---

## Verified UI Screenshots

````carousel
![Chatbot Welcome Screen — gradient header, robot avatar, welcome card, chat input](C:\Users\admin\.gemini\antigravity\brain\21913a35-f09c-44a8-b65e-9ef9d7253f78\ui_screenshot.png)
<!-- slide -->
![Chat in action — RAG pipeline answering "What is RoboticBell?" with ✅ From Website badge](C:\Users\admin\.gemini\antigravity\brain\21913a35-f09c-44a8-b65e-9ef9d7253f78\chat_screenshot.png)
````

---

## System Architecture

```mermaid
flowchart TD
    A["User Question"] --> B["Embedding Model<br/>(MiniLM-L6-v2)"]
    B --> C["FAISS Vector Search<br/>(Top-5 retrieval)"]
    C --> D{"Similarity Score<br/>≥ 0.35?"}
    D -- "YES" --> E["RAG Path<br/>Answer from website context"]
    D -- "NO" --> F["Fallback Path<br/>Llama 3.1 general knowledge"]
    E --> G["Llama 3.1:8b via Ollama"]
    F --> G
    G --> H["Streaming Response<br/>to Streamlit UI"]

    style D fill:#fef3c7,stroke:#d97706
    style E fill:#dcfce7,stroke:#16a34a
    style F fill:#fef3c7,stroke:#d97706
    style G fill:#e0f2fe,stroke:#0ea5e9
```

---

## Project Structure

```
c:\Chat_bot_vrobotics\
│
├── app.py                  # Streamlit UI (chat interface)
├── ingest.py               # Website scraping + embedding pipeline
├── rag_pipeline.py         # Retriever + RAG/fallback logic
├── prompts.py              # Prompt templates
├── requirements.txt        # Python dependencies
├── assets/
│   └── bot_avatar.png      # Robot avatar image
├── data/
│   ├── faiss_index/        # FAISS vector database
│   │   ├── index.faiss
│   │   └── index.pkl
│   └── raw_text/           # Scraped text (debug reference)
└── venv/                   # Python virtual environment
```

---

## Files Created/Modified

### [app.py](file:///c:/Chat_bot_vrobotics/app.py)
Main Streamlit UI with:
- Gradient header with robot avatar and "Online" status
- Welcome card with bot introduction
- Left/right chat bubbles (bot on left, user on right)
- "✅ From Website" / "💡 General Knowledge" source badges
- Thinking animation (bouncing dots) while generating
- Streaming responses from Ollama
- Sidebar with info, clear chat, and quick question buttons
- Custom CSS with Inter font, smooth animations, and responsive design

### [ingest.py](file:///c:/Chat_bot_vrobotics/ingest.py)
Website scraping and embedding pipeline:
- Crawls 30+ pages from roboticbell.vrobotics.in (main + blogs)
- Auto-discovers new links from the website
- Removes navigation, footer, scripts noise
- Extracts page title + meta description as metadata
- Chunks text at 800 chars with 150 char overlap
- Generates embeddings with all-MiniLM-L6-v2 (GPU auto-detection)
- Stores in FAISS vector database locally

### [rag_pipeline.py](file:///c:/Chat_bot_vrobotics/rag_pipeline.py)
Core RAG logic:
- Loads FAISS index + embedding model (with GPU auto-detection)
- Top-5 similarity search with score threshold (0.35)
- RAG path: answers strictly from website context
- Fallback path: uses Llama 3.1 general knowledge with disclaimer
- Streaming support via `generate_response_stream()`
- Uses modern LangChain pipe operator (`prompt | llm`) instead of deprecated `LLMChain`

### [prompts.py](file:///c:/Chat_bot_vrobotics/prompts.py)
Prompt templates:
- **RAG prompt**: Strict grounding — answer ONLY from context, no hallucination
- **Fallback prompt**: Clearly labeled general knowledge with contact info
- **Welcome message**: Lists all topics the bot can help with

### [requirements.txt](file:///c:/Chat_bot_vrobotics/requirements.txt)
All dependencies with version pinning.

---

## 🚀 Setup Instructions (Step-by-Step)

### Step 1: Install Ollama

```powershell
# Download from https://ollama.com/download
# After installing, pull the model:
ollama pull llama3.1:8b
```

> [!IMPORTANT]
> Ollama must be running in the background. Start it with `ollama serve` if it's not auto-started.

### Step 2: Set Up Python Environment

```powershell
cd c:\Chat_bot_vrobotics

# Create virtual environment (if not already done)
python -m venv venv

# Activate it
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Install langchain-huggingface (fixes deprecation warning)
pip install langchain-huggingface
```

### Step 3: Build the Knowledge Base (Ingest Website)

```powershell
# This scrapes the website and builds the FAISS vector database
python ingest.py
```

This will:
1. Scrape ~30 pages from roboticbell.vrobotics.in
2. Extract clean text content
3. Chunk into ~800 char segments
4. Generate embeddings
5. Save FAISS index to `data/faiss_index/`

> [!NOTE]
> First run downloads the embedding model (~80MB). Subsequent runs are faster.

### Step 4: Run the Chatbot

```powershell
streamlit run app.py
```

Open **http://localhost:8501** in your browser. 🎉

---

## ⚙️ Configuration Reference

| Setting | File | Value | Description |
|---------|------|-------|-------------|
| LLM Model | `rag_pipeline.py` | `llama3.1:8b` | Ollama model name |
| Temperature | `rag_pipeline.py` | `0.3` | Low = more factual |
| Top-P | `rag_pipeline.py` | `0.9` | Nucleus sampling |
| Top-K Retrieval | `rag_pipeline.py` | `5` | Documents per query |
| Similarity Threshold | `rag_pipeline.py` | `0.35` | Min score for RAG path |
| Chunk Size | `ingest.py` | `800` chars | ~200 tokens per chunk |
| Chunk Overlap | `ingest.py` | `150` chars | Context preservation |
| Embedding Model | `ingest.py` | `all-MiniLM-L6-v2` | Sentence-transformers |

---

## 🔁 How to Update Data (When Website Changes)

```powershell
# Re-run the ingestion pipeline
python ingest.py

# Restart Streamlit (or it auto-reloads)
streamlit run app.py
```

This will re-scrape all pages, rebuild the FAISS index, and the chatbot will use the updated content.

---

## 🛠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| "Connection refused" error | Run `ollama serve` to start Ollama |
| "Model not found" error | Run `ollama pull llama3.1:8b` |
| "Vector DB not found" error | Run `python ingest.py` first |
| Slow responses | Normal for 8B model on CPU; GPU accelerates via Ollama |
| Wrong answers | Lower `SIMILARITY_THRESHOLD` in `rag_pipeline.py` |
| Missing pages | Add URLs to `PAGES_TO_SCRAPE` in `ingest.py` |

---

## Validation Results

- ✅ **UI loads** — Gradient header, robot avatar, welcome card, chat input
- ✅ **RAG works** — "What is RoboticBell?" answered from website with ✅ From Website badge
- ✅ **Streaming** — Responses stream token-by-token from Ollama
- ✅ **All imports pass** — Streamlit 1.56.0, LangChain 1.2.14, FAISS, sentence-transformers
- ✅ **Ollama online** — llama3.1:8b model loaded and responding
- ✅ **FAISS index** — Successfully loaded with vectors from 30+ scraped pages
