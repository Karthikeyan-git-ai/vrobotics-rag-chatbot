"""
============================================
app.py - Streamlit Chatbot UI for RoboticBell
============================================
Beautiful, modern chat interface with:
- Clean white background with accent colors
- Left/right chat bubbles (bot/user)
- Robot avatar for the bot (from assets folder)
- Thinking animation while generating
- Typing effect for responses
- Streaming output from Ollama
- Clear chat button
- Timestamps on messages
- Source indicators (website vs general knowledge)

Usage:
    streamlit run app.py
"""

import streamlit as st
import time
import base64
import os
from datetime import datetime
from rag_pipeline import RAGPipeline
from prompts import WELCOME_MESSAGE


# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="RoboticBell™ AI Assistant",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# ============================================
# LOAD ROBOT AVATAR IMAGES
# ============================================
# We support multiple avatar states:
#   bot_avatar.png  — default bot avatar (neutral)
#   bot_happy.png   — happy bot (used in welcome)
#   bot_thinking.png — thinking bot (used while generating)
# Falls back to an embedded SVG if no image files are present.

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def load_avatar_as_data_uri(filename):
    """Load an image file and return it as a base64 data URI for HTML embedding."""
    filepath = os.path.join(ASSETS_DIR, filename)
    if not os.path.exists(filepath):
        return None

    # Determine MIME type from extension
    ext = os.path.splitext(filename)[1].lower()
    mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".gif": "image/gif", ".svg": "image/svg+xml", ".webp": "image/webp"}
    mime = mime_map.get(ext, "image/png")

    with open(filepath, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f"data:{mime};base64,{data}"


# Try to load custom avatar images from assets/ folder
AVATAR_DEFAULT = load_avatar_as_data_uri("bot_avatar.png")
AVATAR_HAPPY = load_avatar_as_data_uri("bot_happy.png") or AVATAR_DEFAULT
AVATAR_THINKING = load_avatar_as_data_uri("bot_thinking.png") or AVATAR_DEFAULT

# Fallback: if no images found, use embedded SVG robot
if AVATAR_DEFAULT is None:
    ROBOT_SVG = """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" width="45" height="45">
      <defs>
        <linearGradient id="bodyGrad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" style="stop-color:#e0f2fe;stop-opacity:1" />
          <stop offset="100%" style="stop-color:#7dd3fc;stop-opacity:1" />
        </linearGradient>
        <linearGradient id="screenGrad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" style="stop-color:#1e293b;stop-opacity:1" />
          <stop offset="100%" style="stop-color:#334155;stop-opacity:1" />
        </linearGradient>
      </defs>
      <line x1="60" y1="8" x2="60" y2="20" stroke="#94a3b8" stroke-width="3" stroke-linecap="round"/>
      <circle cx="60" cy="6" r="4" fill="#38bdf8"/>
      <rect x="25" y="20" width="70" height="50" rx="16" fill="url(#bodyGrad)" stroke="#93c5fd" stroke-width="2"/>
      <rect x="33" y="28" width="54" height="34" rx="10" fill="url(#screenGrad)"/>
      <circle cx="48" cy="44" r="7" fill="#67e8f9" opacity="0.9">
        <animate attributeName="r" values="7;5;7" dur="3s" repeatCount="indefinite"/>
      </circle>
      <circle cx="72" cy="44" r="7" fill="#67e8f9" opacity="0.9">
        <animate attributeName="r" values="7;5;7" dur="3s" repeatCount="indefinite"/>
      </circle>
      <path d="M50 52 Q60 59 70 52" stroke="#67e8f9" stroke-width="2.5" fill="none" stroke-linecap="round"/>
      <rect x="16" y="35" width="10" height="18" rx="5" fill="#7dd3fc"/>
      <rect x="94" y="35" width="10" height="18" rx="5" fill="#7dd3fc"/>
      <rect x="35" y="74" width="50" height="35" rx="14" fill="url(#bodyGrad)" stroke="#93c5fd" stroke-width="2"/>
      <circle cx="60" cy="88" r="5" fill="#38bdf8" opacity="0.8">
        <animate attributeName="opacity" values="0.4;1;0.4" dur="2s" repeatCount="indefinite"/>
      </circle>
      <rect x="20" y="78" width="14" height="8" rx="4" fill="#7dd3fc"/>
      <rect x="86" y="78" width="14" height="8" rx="4" fill="#7dd3fc"/>
    </svg>
    """
    svg_b64 = base64.b64encode(ROBOT_SVG.encode()).decode()
    AVATAR_DEFAULT = f"data:image/svg+xml;base64,{svg_b64}"
    AVATAR_HAPPY = AVATAR_DEFAULT
    AVATAR_THINKING = AVATAR_DEFAULT

# The primary avatar used throughout the app
BOT_AVATAR = AVATAR_DEFAULT


# ============================================
# CUSTOM CSS STYLING
# ============================================
def inject_custom_css():
    """Inject modern, clean CSS for the chat interface."""
    st.markdown("""
    <style>
    /* ======== IMPORTS ======== */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ======== GLOBAL STYLES ======== */
    .stApp {
        background: #ffffff !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    /* ======== HEADER ======== */
    .chat-header {
        background: linear-gradient(135deg, #0ea5e9 0%, #2563eb 50%, #7c3aed 100%);
        padding: 20px 28px;
        border-radius: 18px;
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        gap: 16px;
        box-shadow: 0 8px 32px rgba(14, 165, 233, 0.25);
        position: relative;
        overflow: hidden;
    }
    .chat-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 60%);
        animation: headerShimmer 6s ease-in-out infinite;
    }
    @keyframes headerShimmer {
        0%, 100% { transform: translate(0, 0); }
        50% { transform: translate(20px, 10px); }
    }
    .chat-header-avatar {
        width: 56px;
        height: 56px;
        border-radius: 16px;
        background: rgba(255,255,255,0.2);
        backdrop-filter: blur(10px);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        border: 2px solid rgba(255,255,255,0.3);
        z-index: 1;
        overflow: hidden;
    }
    .chat-header-avatar img {
        width: 46px;
        height: 46px;
        object-fit: cover;
        border-radius: 10px;
    }
    .chat-header-info {
        z-index: 1;
    }
    .chat-header-title {
        color: #ffffff;
        font-size: 20px;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.3px;
    }
    .chat-header-subtitle {
        color: rgba(255,255,255,0.8);
        font-size: 13px;
        margin: 2px 0 0 0;
        font-weight: 400;
    }
    .chat-header-status {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(255,255,255,0.15);
        padding: 4px 12px;
        border-radius: 20px;
        margin-top: 6px;
        font-size: 12px;
        color: rgba(255,255,255,0.9);
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #4ade80;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.5; transform: scale(0.8); }
    }

    /* ======== CHAT CONTAINER ======== */
    .chat-container {
        max-width: 800px;
        margin: 0 auto;
        padding: 0 4px;
    }

    /* ======== MESSAGE BUBBLES ======== */
    .message-row {
        display: flex;
        margin-bottom: 18px;
        animation: messageSlideIn 0.4s cubic-bezier(0.16, 1, 0.3, 1);
    }
    @keyframes messageSlideIn {
        from { opacity: 0; transform: translateY(16px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .message-row.bot {
        justify-content: flex-start;
        gap: 12px;
    }
    .message-row.user {
        justify-content: flex-end;
        gap: 12px;
    }

    .bot-avatar {
        width: 40px;
        height: 40px;
        border-radius: 14px;
        background: linear-gradient(135deg, #e0f2fe, #bae6fd);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 2px;
        border: 1.5px solid #93c5fd;
        box-shadow: 0 3px 10px rgba(14, 165, 233, 0.15);
        overflow: hidden;
    }
    .bot-avatar img {
        width: 32px;
        height: 32px;
        object-fit: cover;
        border-radius: 8px;
    }

    .user-avatar {
        width: 40px;
        height: 40px;
        border-radius: 14px;
        background: linear-gradient(135deg, #2563eb, #7c3aed);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 2px;
        color: white;
        font-weight: 700;
        font-size: 14px;
        box-shadow: 0 3px 10px rgba(37, 99, 235, 0.2);
    }

    .message-bubble {
        max-width: 75%;
        padding: 14px 18px;
        border-radius: 18px;
        font-size: 14.5px;
        line-height: 1.65;
        position: relative;
        word-wrap: break-word;
    }

    .message-bubble.bot {
        background: #f1f5f9;
        color: #1e293b;
        border-bottom-left-radius: 6px;
        border: 1px solid #e2e8f0;
    }
    .message-bubble.user {
        background: linear-gradient(135deg, #2563eb, #3b82f6);
        color: #ffffff;
        border-bottom-right-radius: 6px;
        box-shadow: 0 3px 14px rgba(37, 99, 235, 0.25);
    }

    .message-time {
        font-size: 11px;
        margin-top: 6px;
        opacity: 0.55;
    }
    .message-bubble.bot .message-time { color: #64748b; }
    .message-bubble.user .message-time { color: rgba(255,255,255,0.7); }

    /* Source badges */
    .source-badge {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        font-size: 10.5px;
        padding: 3px 10px;
        border-radius: 20px;
        margin-top: 8px;
        font-weight: 500;
    }
    .source-badge.website {
        background: #dcfce7;
        color: #16a34a;
        border: 1px solid #bbf7d0;
    }
    .source-badge.fallback {
        background: #fef3c7;
        color: #d97706;
        border: 1px solid #fde68a;
    }

    /* ======== THINKING ANIMATION ======== */
    .thinking-container {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 18px;
        animation: messageSlideIn 0.3s ease-out;
    }
    .thinking-bubble {
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        padding: 16px 22px;
        border-radius: 18px;
        border-bottom-left-radius: 6px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .thinking-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: linear-gradient(135deg, #3b82f6, #7c3aed);
        animation: thinkingBounce 1.4s infinite ease-in-out;
    }
    .thinking-dot:nth-child(1) { animation-delay: 0s; }
    .thinking-dot:nth-child(2) { animation-delay: 0.2s; }
    .thinking-dot:nth-child(3) { animation-delay: 0.4s; }
    @keyframes thinkingBounce {
        0%, 80%, 100% { transform: scale(0.5); opacity: 0.3; }
        40% { transform: scale(1.1); opacity: 1; }
    }
    .thinking-text {
        font-size: 13px;
        color: #94a3b8;
        margin-left: 6px;
        font-style: italic;
    }

    /* ======== WELCOME CARD ======== */
    .welcome-card {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 50%, #f5f3ff 100%);
        border: 1px solid #bae6fd;
        border-radius: 20px;
        padding: 28px;
        margin-bottom: 24px;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    .welcome-card::after {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: radial-gradient(circle at 30% 50%, rgba(59, 130, 246, 0.05) 0%, transparent 50%),
                    radial-gradient(circle at 70% 50%, rgba(124, 58, 237, 0.05) 0%, transparent 50%);
        pointer-events: none;
    }
    .welcome-card h3 {
        color: #0369a1;
        margin: 0 0 8px 0;
        font-size: 18px;
        position: relative;
        z-index: 1;
    }
    .welcome-card p {
        color: #475569;
        font-size: 14px;
        margin: 0;
        line-height: 1.6;
        position: relative;
        z-index: 1;
    }
    .welcome-avatar {
        width: 72px;
        height: 72px;
        border-radius: 20px;
        margin: 0 auto 12px auto;
        display: block;
        object-fit: cover;
        border: 2px solid #93c5fd;
        box-shadow: 0 4px 16px rgba(14, 165, 233, 0.2);
    }

    /* ======== INPUT AREA ======== */
    .stChatInput {
        border-top: 1px solid #e2e8f0;
    }
    .stChatInput > div {
        background: #ffffff !important;
    }
    .stChatInput textarea {
        background: #f8fafc !important;
        border: 2px solid #e2e8f0 !important;
        border-radius: 14px !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 14.5px !important;
        padding: 12px 16px !important;
        transition: border-color 0.2s ease !important;
    }
    .stChatInput textarea:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1) !important;
    }

    /* ======== SIDEBAR ======== */
    .sidebar-title {
        font-size: 15px;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 12px;
    }
    section[data-testid="stSidebar"] {
        background: #fafbfc;
        border-right: 1px solid #e2e8f0;
    }

    /* ======== CLEAR BUTTON ======== */
    .stButton > button {
        background: linear-gradient(135deg, #ef4444, #dc2626) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 8px 20px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 2px 8px rgba(239, 68, 68, 0.25) !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 16px rgba(239, 68, 68, 0.35) !important;
    }

    /* ======== SCROLLBAR ======== */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: #94a3b8; }

    /* ======== RESPONSIVE ======== */
    @media (max-width: 768px) {
        .message-bubble { max-width: 88%; font-size: 13.5px; }
        .chat-header { padding: 16px 20px; border-radius: 14px; }
        .chat-header-title { font-size: 17px; }
        .bot-avatar, .user-avatar { width: 34px; height: 34px; }
    }
    </style>
    """, unsafe_allow_html=True)


# ============================================
# UI RENDERING FUNCTIONS
# ============================================

def render_header():
    """Render the chat header with robot avatar and status."""
    st.markdown(f"""
    <div class="chat-header">
        <div class="chat-header-avatar">
            <img src="{BOT_AVATAR}" alt="RoboticBell AI">
        </div>
        <div class="chat-header-info">
            <p class="chat-header-title">RoboticBell™ AI Assistant</p>
            <p class="chat-header-subtitle">Ask me anything about RoboticBell products & features</p>
            <div class="chat-header-status">
                <div class="status-dot"></div>
                Online — Powered by Llama 3.1
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_bot_message(message, timestamp=None, source=None):
    """Render a bot message bubble with avatar (left side)."""
    time_str = timestamp or datetime.now().strftime("%I:%M %p")

    # Source badge HTML
    source_html = ""
    if source == "website":
        source_html = '<div class="source-badge website">✅ From Website</div>'
    elif source == "general_knowledge":
        source_html = '<div class="source-badge fallback">💡 General Knowledge</div>'

    # Convert newlines to <br> for proper HTML display
    formatted_message = message.replace("\n", "<br>")

    st.markdown(f"""
    <div class="message-row bot">
        <div class="bot-avatar">
            <img src="{BOT_AVATAR}" alt="Bot">
        </div>
        <div class="message-bubble bot">
            {formatted_message}
            {source_html}
            <div class="message-time">{time_str}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_user_message(message, timestamp=None):
    """Render a user message bubble (right side)."""
    time_str = timestamp or datetime.now().strftime("%I:%M %p")

    st.markdown(f"""
    <div class="message-row user">
        <div class="message-bubble user">
            {message}
            <div class="message-time">{time_str}</div>
        </div>
        <div class="user-avatar">You</div>
    </div>
    """, unsafe_allow_html=True)


def render_thinking():
    """Render the thinking/typing animation with bouncing dots."""
    avatar = AVATAR_THINKING or BOT_AVATAR
    return st.markdown(f"""
    <div class="thinking-container">
        <div class="bot-avatar">
            <img src="{avatar}" alt="Bot">
        </div>
        <div class="thinking-bubble">
            <div class="thinking-dot"></div>
            <div class="thinking-dot"></div>
            <div class="thinking-dot"></div>
            <span class="thinking-text">Thinking...</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_welcome_card():
    """Render a welcome card with the bot avatar and description."""
    avatar = AVATAR_HAPPY or BOT_AVATAR
    st.markdown(f"""
    <div class="welcome-card">
        <img src="{avatar}" class="welcome-avatar" alt="RoboticBell AI">
        <h3>Welcome to RoboticBell™ AI Assistant</h3>
        <p>
            I'm powered by <strong>Llama 3.1</strong> and know everything about the
            <strong>RoboticBell website</strong>. Ask me about products, features,
            pricing, microlearning, NEP 2020 alignment, and more!
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Render the sidebar with info and controls."""
    with st.sidebar:
        st.markdown(f"""
        <div style="text-align:center; padding: 16px 0;">
            <img src="{BOT_AVATAR}" width="80" style="margin-bottom: 8px; border-radius: 18px; border: 2px solid #93c5fd;">
            <h3 style="margin:0; color:#1e293b;">RoboticBell™ AI</h3>
            <p style="color:#64748b; font-size:13px; margin:4px 0 0 0;">Website Knowledge Assistant</p>
        </div>
        <hr style="border: none; border-top: 1px solid #e2e8f0; margin: 16px 0;">
        """, unsafe_allow_html=True)

        st.markdown("##### 🧠 How it works")
        st.markdown("""
        1. Your question is searched against the **RoboticBell website** content
        2. If relevant info is found → answer comes from the **website** ✅
        3. If not found → the AI uses **general knowledge** 💡
        """)

        st.markdown("---")
        st.markdown("##### ℹ️ About")
        st.markdown("""
        - **Model:** Llama 3.1 (8B) via Ollama
        - **Vectors:** FAISS + MiniLM-L6-v2
        - **Source:** roboticbell.vrobotics.in
        - **Temp:** 0.3 (factual mode)
        """)

        st.markdown("---")

        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True, key="clear_chat"):
            st.session_state.messages = []
            st.session_state.messages.append({
                "role": "assistant",
                "content": WELCOME_MESSAGE,
                "timestamp": datetime.now().strftime("%I:%M %p"),
                "source": None
            })
            st.rerun()

        st.markdown("---")

        # Quick question buttons
        st.markdown("##### 💬 Quick Questions")
        quick_questions = [
            "What is RoboticBell?",
            "What products are available?",
            "How does the AI Birthday Wisher work?",
            "What is microlearning?",
            "How to contact V ROBOTICS?",
        ]
        for q in quick_questions:
            if st.button(f"→ {q}", key=f"quick_{q}", use_container_width=True):
                st.session_state.quick_question = q
                st.rerun()

        st.markdown("---")
        st.markdown("""
        <div style="text-align:center; padding: 8px 0;">
            <p style="color:#94a3b8; font-size:11px; margin:0;">
                Built with ❤️ using Streamlit<br>
                © 2025 V ROBOTICS™
            </p>
        </div>
        """, unsafe_allow_html=True)


# ============================================
# INITIALIZE SESSION STATE
# ============================================

def init_session_state():
    """Initialize all session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
        # Add welcome message
        st.session_state.messages.append({
            "role": "assistant",
            "content": WELCOME_MESSAGE,
            "timestamp": datetime.now().strftime("%I:%M %p"),
            "source": None
        })

    if "quick_question" not in st.session_state:
        st.session_state.quick_question = None


@st.cache_resource(show_spinner=False)
def load_pipeline():
    """
    Load the RAG pipeline (cached so it only loads once).
    Returns (pipeline, error_message).
    """
    try:
        pipeline = RAGPipeline()
        return pipeline, None
    except FileNotFoundError as e:
        return None, str(e)
    except Exception as e:
        return None, f"Error initializing pipeline: {str(e)}"


# ============================================
# MAIN APPLICATION
# ============================================

def main():
    """Main Streamlit application entry point."""

    # Inject custom CSS
    inject_custom_css()

    # Initialize session state
    init_session_state()

    # Render sidebar
    render_sidebar()

    # Render header
    render_header()

    # Load RAG pipeline
    with st.spinner("🔄 Loading AI models... This may take a moment on first run."):
        pipeline, error = load_pipeline()

    if error:
        st.error(f"""
        ⚠️ **Pipeline Error:** {error}

        **Quick Fix:**
        1. Make sure Ollama is running: `ollama serve`
        2. Pull the model: `ollama pull llama3.1:8b`
        3. Run the ingestion: `python ingest.py`
        4. Restart the app: `streamlit run app.py`
        """)
        return

    # ======== WELCOME CARD (only if first messages) ========
    if len(st.session_state.messages) <= 1:
        render_welcome_card()

    # ======== CHAT HISTORY ========
    # Render all previous messages
    for msg in st.session_state.messages:
        if msg["role"] == "assistant":
            render_bot_message(
                msg["content"],
                timestamp=msg.get("timestamp"),
                source=msg.get("source")
            )
        else:
            render_user_message(
                msg["content"],
                timestamp=msg.get("timestamp")
            )

    # ======== CHECK FOR QUICK QUESTION FROM SIDEBAR ========
    user_input = None
    if st.session_state.quick_question:
        user_input = st.session_state.quick_question
        st.session_state.quick_question = None

    # ======== USER INPUT ========
    chat_input = st.chat_input("Ask about RoboticBell products, features, pricing...")
    if chat_input:
        user_input = chat_input

    if user_input:
        # Get current timestamp
        timestamp = datetime.now().strftime("%I:%M %p")

        # Add user message to history
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
            "timestamp": timestamp
        })

        # Render the user message immediately
        render_user_message(user_input, timestamp)

        # Show thinking animation
        thinking_placeholder = st.empty()
        with thinking_placeholder:
            render_thinking()

        # ======== GENERATE RESPONSE ========
        try:
            # Use streaming for real-time output
            response_placeholder = st.empty()
            full_response = ""
            source = "website"

            # Stream tokens from RAG pipeline
            for chunk in pipeline.generate_response_stream(user_input):
                if chunk["type"] == "metadata":
                    source = chunk["source"]
                elif chunk["type"] == "token":
                    full_response += chunk["token"]

            # Clear thinking animation
            thinking_placeholder.empty()

            # Get response timestamp
            response_timestamp = datetime.now().strftime("%I:%M %p")

            # Render the complete bot response
            with response_placeholder:
                render_bot_message(full_response, response_timestamp, source)

            # Save to session state
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "timestamp": response_timestamp,
                "source": source
            })

        except Exception as e:
            thinking_placeholder.empty()
            error_msg = f"❌ Sorry, I encountered an error: {str(e)}"

            # Check for common errors and add helpful messages
            error_str = str(e).lower()
            if "connection" in error_str or "refused" in error_str:
                error_msg += "\n\n💡 **Tip:** Make sure Ollama is running (`ollama serve`)"
            elif "model" in error_str:
                error_msg += "\n\n💡 **Tip:** Make sure the model is pulled (`ollama pull llama3.1:8b`)"

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_msg,
                "timestamp": datetime.now().strftime("%I:%M %p"),
                "source": None
            })
            render_bot_message(error_msg)


# ============================================
# RUN THE APP
# ============================================
if __name__ == "__main__":
    main()
