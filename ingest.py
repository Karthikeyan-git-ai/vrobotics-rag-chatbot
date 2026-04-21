"""
============================================
ingest.py - Website Scraping + Embedding Pipeline
============================================
This script:
1. Crawls the RoboticBell website (all accessible pages)
2. Extracts clean text content (removes nav/footer noise)
3. Chunks the text into manageable segments with overlap
4. Generates embeddings using sentence-transformers (all-MiniLM-L6-v2)
5. Stores embeddings in a FAISS vector database locally

Run this script ONCE to build the knowledge base.
Re-run whenever the website content changes.

Usage:
    python ingest.py
"""

import os
import re
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings


# ============================================
# CONFIGURATION
# ============================================

# Base URL of the website to scrape
BASE_URL = "https://roboticbell.vrobotics.in"

# Directory to store the FAISS vector database
VECTOR_DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "faiss_index")

# Directory to store raw scraped text (for debugging/reference)
RAW_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw_text")

# Embedding model - runs locally, no API key needed
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Chunking parameters (500-800 tokens ≈ 2000-3200 characters)
CHUNK_SIZE = 800       # Target chunk size in characters
CHUNK_OVERLAP = 150    # Overlap between chunks to preserve context

# All known pages to scrape from the website (discovered from navigation + sitemaps)
PAGES_TO_SCRAPE = [
    # Main pages
    "https://roboticbell.vrobotics.in/",
    "https://roboticbell.vrobotics.in/faq.php",
    "https://roboticbell.vrobotics.in/ultimate/",
    "https://roboticbell.vrobotics.in/economy/",
    "https://roboticbell.vrobotics.in/gong/",
    "https://roboticbell.vrobotics.in/downloads/",
    "https://roboticbell.vrobotics.in/privacy-policy.html",
    "https://roboticbell.vrobotics.in/terms-of-service.html",
    # Blog pages — rich knowledge content
    "https://roboticbell.vrobotics.in/blogs/Connecting-National-Leadership-with-Every-Student/index.html",
    "https://roboticbell.vrobotics.in/blogs/KI-Roboticbell/index.html",
    "https://roboticbell.vrobotics.in/blogs/NEP-PMSHRI-alignment/index.html",
    "https://roboticbell.vrobotics.in/blogs/RoboticbellAI-The-living-conciouness-of-your-school/index.html",
    "https://roboticbell.vrobotics.in/blogs/about-me/index.html",
    "https://roboticbell.vrobotics.in/blogs/abundant-human-knowledge-through-AI/index.html",
    "https://roboticbell.vrobotics.in/blogs/adopting-digital-guru-for-your-school/index.html",
    "https://roboticbell.vrobotics.in/blogs/ai-brithday-wisher/index.html",
    "https://roboticbell.vrobotics.in/blogs/bible-stories/index.html",
    "https://roboticbell.vrobotics.in/blogs/choosing-right-automatic-bell/index.html",
    "https://roboticbell.vrobotics.in/blogs/digital-guruji-frogs-in-the-well/index.html",
    "https://roboticbell.vrobotics.in/blogs/gita-aiguruji/index.html",
    "https://roboticbell.vrobotics.in/blogs/health-tips/index.html",
    "https://roboticbell.vrobotics.in/blogs/how-ai-radio-jockey-changes-the-face-of-your-school/index.html",
    "https://roboticbell.vrobotics.in/blogs/indian-knowledge-system/index.html",
    "https://roboticbell.vrobotics.in/blogs/introducing-ai-radio-jockey/index.html",
    "https://roboticbell.vrobotics.in/blogs/introducing-roboticbell-version2026/index.html",
    "https://roboticbell.vrobotics.in/blogs/mahabharatha-stories/index.html",
    "https://roboticbell.vrobotics.in/blogs/malayalam-brochure/index.html",
    "https://roboticbell.vrobotics.in/blogs/proverb-of-the-day/index.html",
    "https://roboticbell.vrobotics.in/blogs/ramayana-stories/index.html",
    "https://roboticbell.vrobotics.in/blogs/roboticbell-PMSHRI-pitch/index.html",
    "https://roboticbell.vrobotics.in/blogs/roboticbell-problem-statement/index.html",
    "https://roboticbell.vrobotics.in/blogs/school-birthdaywish-significance/index.html",
    "https://roboticbell.vrobotics.in/blogs/spoken-english-coaching/index.html",
    "https://roboticbell.vrobotics.in/blogs/subhashitham-aiguruji/index.html",
]

# Request headers to mimic a browser
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


# ============================================
# STEP 1: WEB SCRAPING FUNCTIONS
# ============================================

def fetch_page(url):
    """
    Fetch a single web page and return its HTML content.
    Returns None if the fetch fails.
    """
    try:
        print(f"  [FETCH] {url}")
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
        return response.text
    except requests.RequestException as e:
        print(f"  [WARN]  Failed to fetch {url}: {e}")
        return None


def extract_clean_text(html, url):
    """
    Extract clean, meaningful text from HTML.
    Removes navigation, footer, scripts, styles, and other noise.
    """
    soup = BeautifulSoup(html, "lxml")

    # --- Remove noisy elements ---
    noise_tags = [
        "nav", "footer", "header", "script", "style", "noscript",
        "iframe", "form", "button", "input", "select", "textarea"
    ]
    for tag in noise_tags:
        for element in soup.find_all(tag):
            element.decompose()

    # Remove elements by common CSS classes/IDs
    noise_selectors = [
        ".navbar", ".nav", ".footer", ".sidebar", ".menu",
        ".cookie-banner", ".popup", ".modal", ".advertisement",
        "#navbar", "#footer", "#sidebar", "#menu",
        "[role='navigation']", "[role='banner']"
    ]
    for selector in noise_selectors:
        for element in soup.select(selector):
            element.decompose()

    # --- Extract page title ---
    title = ""
    title_tag = soup.find("title")
    if title_tag:
        title = title_tag.get_text(strip=True)

    # --- Extract meta description ---
    meta_desc = ""
    meta_tag = soup.find("meta", attrs={"name": "description"})
    if meta_tag and meta_tag.get("content"):
        meta_desc = meta_tag["content"]

    # --- Extract meaningful text ---
    text = soup.get_text(separator="\n", strip=True)

    # Clean up whitespace
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    clean_text = "\n".join(lines)

    # Remove very short lines (likely UI elements / button labels)
    meaningful_lines = []
    for line in clean_text.split("\n"):
        if len(line) >= 10 or line.startswith(("-", "•", "*", "#")):
            meaningful_lines.append(line)

    clean_text = "\n".join(meaningful_lines)

    # Add source URL and title as metadata prefix for context
    header = f"Source: {url}\n"
    if title:
        header += f"Page Title: {title}\n"
    if meta_desc:
        header += f"Description: {meta_desc}\n"
    header += "\n"

    clean_text = header + clean_text

    return clean_text


def discover_links(html, base_url):
    """
    Discover additional links on a page that belong to the same domain.
    This ensures we crawl all sub-pages automatically.
    """
    soup = BeautifulSoup(html, "lxml")
    domain = urlparse(base_url).netloc
    links = set()

    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"]
        full_url = urljoin(base_url, href)

        # Only keep links from the same domain
        if urlparse(full_url).netloc == domain:
            # Remove fragment identifiers (#section)
            full_url = full_url.split("#")[0]
            # Remove trailing slashes for consistency
            full_url = full_url.rstrip("/") if not full_url.endswith("/") else full_url
            # Skip file downloads, images, etc.
            skip_extensions = [".apk", ".zip", ".pdf", ".jpg", ".png", ".gif", ".mp3", ".mp4", ".svg"]
            if not any(full_url.lower().endswith(ext) for ext in skip_extensions):
                links.add(full_url)

    return list(links)


def scrape_website():
    """
    Main scraping function: fetches all pages and extracts clean text.
    Returns a list of documents (each is a dict with 'text' and 'source').
    """
    print("\n" + "=" * 60)
    print("  STEP 1: SCRAPING WEBSITE")
    print("=" * 60)

    # Collect all URLs to scrape (start with known pages + discover more)
    all_urls = set(PAGES_TO_SCRAPE)
    visited = set()
    documents = []

    # First pass: scrape known pages and discover new links
    for url in list(all_urls):
        if url in visited:
            continue
        visited.add(url)

        html = fetch_page(url)
        if html is None:
            continue

        # Discover additional links from this page
        new_links = discover_links(html, BASE_URL)
        for link in new_links:
            if link not in visited:
                all_urls.add(link)

        # Extract clean text
        text = extract_clean_text(html, url)
        if len(text.strip()) > 50:  # Only keep pages with meaningful content
            documents.append({
                "text": text,
                "source": url
            })

        # Be polite - small delay between requests
        time.sleep(0.5)

    # Second pass: scrape any newly discovered links
    for url in list(all_urls):
        if url in visited:
            continue
        visited.add(url)

        html = fetch_page(url)
        if html is None:
            continue

        text = extract_clean_text(html, url)
        if len(text.strip()) > 50:
            documents.append({
                "text": text,
                "source": url
            })

        time.sleep(0.5)

    print(f"\n  [OK] Scraped {len(documents)} pages successfully!")
    return documents


# ============================================
# STEP 2: SAVE RAW TEXT (for debugging)
# ============================================

def save_raw_text(documents):
    """
    Save raw scraped text to files for debugging and reference.
    Useful for verifying what content was extracted.
    """
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    for i, doc in enumerate(documents):
        # Create a safe filename from the URL
        parsed = urlparse(doc["source"])
        safe_name = parsed.path.strip("/").replace("/", "_") or "homepage"
        filename = f"{i+1}_{safe_name}.txt"
        filepath = os.path.join(RAW_DATA_DIR, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(doc["text"])

    print(f"  [OK] Saved raw text to {RAW_DATA_DIR}")


# ============================================
# STEP 3: CHUNK DOCUMENTS
# ============================================

def chunk_documents(documents):
    """
    Split documents into smaller chunks for embedding.
    Uses RecursiveCharacterTextSplitter for intelligent splitting.

    Chunk size: 800 chars (~200 tokens)
    Chunk overlap: 150 chars (~37 tokens)
    """
    print("\n" + "=" * 60)
    print("  STEP 2: CHUNKING DOCUMENTS")
    print("=" * 60)

    # Create text splitter with overlap for context preservation
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
        is_separator_regex=False,
    )

    all_chunks = []
    all_metadatas = []

    for doc in documents:
        # Split each document into chunks
        chunks = text_splitter.split_text(doc["text"])

        for j, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadatas.append({
                "source": doc["source"],
                "chunk_index": j,
                "total_chunks": len(chunks)
            })

    print(f"  [OK] Created {len(all_chunks)} chunks from {len(documents)} documents")
    if all_chunks:
        avg_size = sum(len(c) for c in all_chunks) // len(all_chunks)
        print(f"  [INFO] Average chunk size: {avg_size} characters")
        print(f"  [INFO] Min chunk size: {min(len(c) for c in all_chunks)} characters")
        print(f"  [INFO] Max chunk size: {max(len(c) for c in all_chunks)} characters")

    return all_chunks, all_metadatas


# ============================================
# STEP 4: GENERATE EMBEDDINGS & BUILD VECTOR DB
# ============================================

def build_vector_database(chunks, metadatas):
    """
    Generate embeddings for all chunks and store in FAISS.
    Uses sentence-transformers all-MiniLM-L6-v2 model.
    """
    print("\n" + "=" * 60)
    print("  STEP 3: BUILDING VECTOR DATABASE")
    print("=" * 60)

    # Detect GPU availability for embeddings
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  [INFO] Using device: {device}")
    if device == "cuda":
        print(f"  [INFO] GPU: {torch.cuda.get_device_name(0)}")

    # Initialize the embedding model
    # This model runs locally - no API key needed
    # It will download automatically on first run (~80MB)
    print("  [INFO] Loading embedding model (first run downloads ~80MB)...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "device": device  # Use GPU if available, falls back to CPU
        },
        encode_kwargs={
            "normalize_embeddings": True,  # Better for similarity search
            "batch_size": 64 if device == "cuda" else 32  # Larger batch on GPU
        }
    )

    print(f"  [INFO] Generating embeddings for {len(chunks)} chunks...")
    print(f"  [INFO] This may take a few minutes...")

    start = time.time()

    # Build FAISS index from chunks
    vector_store = FAISS.from_texts(
        texts=chunks,
        embedding=embeddings,
        metadatas=metadatas
    )

    elapsed = time.time() - start
    print(f"  [OK] Embeddings generated in {elapsed:.1f} seconds")

    # Save the vector database to disk
    os.makedirs(VECTOR_DB_DIR, exist_ok=True)
    vector_store.save_local(VECTOR_DB_DIR)

    print(f"  [OK] Vector database saved to {VECTOR_DB_DIR}")
    print(f"  [OK] Total vectors stored: {len(chunks)}")

    return vector_store


# ============================================
# MAIN EXECUTION
# ============================================

def main():
    """
    Main function - runs the complete ingestion pipeline.
    """
    print("\n" + "=" * 60)
    print("  🤖 ROBOTICBELL WEBSITE INGESTION PIPELINE")
    print("  Building knowledge base from website content...")
    print("=" * 60)

    start_time = time.time()

    # Step 1: Scrape the website
    documents = scrape_website()

    if not documents:
        print("\n  [ERROR] No documents were scraped! Check your internet connection.")
        return

    # Step 2: Save raw text for debugging
    save_raw_text(documents)

    # Step 3: Chunk the documents
    chunks, metadatas = chunk_documents(documents)

    if not chunks:
        print("\n  [ERROR] No chunks created! Check the scraping output.")
        return

    # Step 4: Build vector database
    vector_store = build_vector_database(chunks, metadatas)

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"  ✅ INGESTION COMPLETE!")
    print(f"  📄 Pages scraped: {len(documents)}")
    print(f"  📦 Chunks created: {len(chunks)}")
    print(f"  ⏱️  Time taken: {elapsed:.1f} seconds")
    print(f"  💾 Vector DB saved to: {VECTOR_DB_DIR}")
    print("=" * 60)
    print("\n  🚀 You can now run the chatbot with: streamlit run app.py\n")


if __name__ == "__main__":
    main()
