"""
Nexa AI — Intelligent Personal Assistant
=========================================
Streamlit + Groq (GPT-OSS) + Whisper + gTTS + Hugging Face image generation.

Features
--------
* Chat with memory, multiple conversations, multilingual replies
* Live web search (Groq built-in ``browser_search``) with source links
* Document intelligence (PDF / DOCX / TXT): summaries, key points, Q&A
* Image generation (Hugging Face Inference API) with download
* Voice assistant (Groq Whisper -> model -> gTTS)

Secrets (Streamlit Secrets or environment variables)
----------------------------------------------------
GROQ_API_KEY   required  – https://console.groq.com/keys
HF_TOKEN       optional  – only needed for image generation
HF_IMAGE_MODEL optional  – defaults to black-forest-labs/FLUX.1-schnell
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import io
import os
import re
import uuid

import streamlit as st

st.set_page_config(
    page_title="Nexa AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dependency check: show exactly what is missing instead of crashing.
import importlib.util

_REQUIRED = {
    "docx": "python-docx",
    "fitz": "pymupdf",
    "groq": "groq",
    "gtts": "gTTS",
    "huggingface_hub": "huggingface_hub",
    "langdetect": "langdetect",
    "PIL": "Pillow",
}
_missing = [pkg for mod, pkg in _REQUIRED.items() if importlib.util.find_spec(mod) is None]
if _missing:
    st.error("**Missing Python packages:** " + ", ".join(f"`{p}`" for p in _missing))
    st.markdown(
        "`requirements.txt` was not installed. Make sure it sits **in the same folder as "
        "`app.py`** (the repository root) and is named exactly `requirements.txt`, then "
        "reboot the app (**Manage app → ⋮ → Reboot app**).\n\nLocally, run:\n\n"
        "```bash\npip install -r requirements.txt\n```"
    )
    st.stop()

import docx  # python-docx
import fitz  # PyMuPDF
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    RateLimitError,
)
from gtts import gTTS
from huggingface_hub import InferenceClient

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

MODELS = {
    "GPT-OSS 20B · fast": "openai/gpt-oss-20b",
    "GPT-OSS 120B · stronger": "openai/gpt-oss-120b",
    "Llama 3.3 70B": "llama-3.3-70b-versatile",
}
SEARCH_MODELS = {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}  # support browser_search
WHISPER_MODEL = "whisper-large-v3-turbo"
DEFAULT_IMAGE_MODEL = "black-forest-labs/FLUX.1-schnell"

# name -> (name used in prompts, gTTS code)
LANGUAGES: dict[str, tuple[str, str] | None] = {
    "Auto-detect": None,
    "English": ("English", "en"),
    "Urdu": ("Urdu (in Urdu script)", "ur"),
    "Roman Urdu": ("Roman Urdu (Urdu written in Latin letters)", "hi"),
    "Arabic": ("Arabic", "ar"),
    "Indonesian": ("Indonesian", "id"),
    "Hindi": ("Hindi", "hi"),
    "French": ("French", "fr"),
    "Spanish": ("Spanish", "es"),
    "German": ("German", "de"),
    "Turkish": ("Turkish", "tr"),
    "Chinese": ("Simplified Chinese", "zh-CN"),
}
WHISPER_TO_TTS = {
    "english": "en", "urdu": "ur", "arabic": "ar", "indonesian": "id",
    "hindi": "hi", "french": "fr", "spanish": "es", "german": "de",
    "turkish": "tr", "chinese": "zh-CN",
}

MAX_HISTORY = 20            # messages sent to the model as memory
DOC_FULL_CHARS = 14_000     # below this, whole documents go into the prompt
DOC_CONTEXT_CHARS = 12_000  # above it, only the most relevant excerpts do
SUMMARY_DIRECT_CHARS = 16_000
SUMMARY_PART_CHARS = 10_000
SUMMARY_MAX_PARTS = 10

CHAT, DOCS, IMAGES, VOICE = "💬 Chat", "📄 Documents", "🎨 Images", "🎙️ Voice"

SUGGESTIONS = [
    "Explain how neural networks learn, with a simple example",
    "Roman Urdu mein mujhe Python ke OOP concepts samjhao",
    "What are the latest developments in AI this week?",
    "Write a Python function that checks if a string is a palindrome",
]

STYLES = {
    "None": "",
    "Photorealistic": ", ultra-detailed photorealistic photograph, natural lighting",
    "Digital art": ", polished digital illustration, vibrant colors",
    "Anime": ", anime style, clean line art, soft shading",
    "3D render": ", 3D render, studio lighting, high detail",
    "Watercolor": ", delicate watercolor painting, visible paper texture",
}
SIZES = {
    "Square · 1024×1024": (1024, 1024),
    "Landscape · 1344×768": (1344, 768),
    "Portrait · 768×1344": (768, 1344),
}

# ──────────────────────────────────────────────────────────────────────────────
# Styling
# ──────────────────────────────────────────────────────────────────────────────

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Noto+Naskh+Arabic:wght@400;600&display=swap');
:root{--nx-ink:#101B3B;--nx-blue:#3B3FE0;--nx-aqua:#19B5C4;--nx-bg:#F5F7FB;--nx-line:#E3E8F2;--nx-mute:#5B6785;}
.stApp, .stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp label, .stApp textarea, .stApp input, .stApp button, .stApp [data-baseweb="select"]{
  font-family:'Plus Jakarta Sans','Noto Naskh Arabic',system-ui,sans-serif;
}
.stApp{background:var(--nx-bg);}
.block-container{padding-top:2rem;max-width:920px;}
#MainMenu, footer{visibility:hidden;}

/* Sidebar */
section[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--nx-line);}
.nx-brand{display:flex;align-items:center;gap:.7rem;margin:.2rem 0 1rem;}
.nx-brand img{width:40px;height:40px;}
.nx-name{font-weight:800;font-size:1.25rem;color:var(--nx-ink);letter-spacing:-.02em;line-height:1.1;}
.nx-tag{font-size:.78rem;color:var(--nx-mute);}
.stButton>button, .stDownloadButton>button{width:100%;border-radius:12px;font-weight:600;}
.stButton>button[kind="primary"], button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(135deg,var(--nx-blue),var(--nx-aqua));border:0;color:#fff;}

/* Chat */
div[data-testid="stChatMessage"]{background:#fff;border:1px solid var(--nx-line);
  border-radius:18px;padding:.9rem 1.1rem;margin-bottom:.6rem;}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){
  background:linear-gradient(135deg,rgba(59,63,224,.07),rgba(25,181,196,.09));
  border-color:rgba(59,63,224,.18);}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li{
  unicode-bidi:plaintext;text-align:start;line-height:1.65;}
div[data-testid="stChatInput"]{border-radius:16px;}

/* Welcome */
.nx-hero{padding:2.2rem 0 1.2rem;}
.nx-hero h1{font-size:2.2rem;font-weight:800;letter-spacing:-.025em;color:var(--nx-ink);margin:0 0 .4rem;}
.nx-hero p{color:var(--nx-mute);font-size:1.02rem;max-width:34rem;margin:0;}
.nx-page-title{font-size:1.7rem;font-weight:800;letter-spacing:-.02em;color:var(--nx-ink);margin:0;}
.nx-page-sub{color:var(--nx-mute);margin:.2rem 0 1.2rem;}

@media (max-width:640px){
  .block-container{padding:1rem .75rem;}
  .nx-hero h1{font-size:1.6rem;}
}
</style>
"""

LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#3B3FE0"/><stop offset="1" stop-color="#19B5C4"/>'
    '</linearGradient></defs><rect width="40" height="40" rx="11" fill="url(#g)"/>'
    '<path d="M12 29V11l16 18V11" fill="none" stroke="#fff" stroke-width="3.2" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)
LOGO_URI = "data:image/svg+xml;base64," + base64.b64encode(LOGO_SVG.encode()).decode()


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Secrets, clients, errors
# ──────────────────────────────────────────────────────────────────────────────

def get_secret(name: str) -> str | None:
    """Read from Streamlit Secrets first, then environment variables."""
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    return value or os.environ.get(name)


@st.cache_resource(show_spinner=False)
def _groq(api_key: str) -> Groq:
    return Groq(api_key=api_key, max_retries=2)


def get_client() -> Groq | None:
    key = get_secret("GROQ_API_KEY")
    return _groq(key) if key else None


def require_client(client: Groq | None) -> Groq:
    if client is None:
        st.error("**Groq API key not found.**")
        st.markdown(
            "Add it to `.streamlit/secrets.toml` (local) or to **Settings → Secrets** "
            "on Streamlit Community Cloud:\n\n```toml\nGROQ_API_KEY = \"gsk_...\"\n```\n"
            "Create a free key at https://console.groq.com/keys"
        )
        st.stop()
    return client


def friendly_error(e: Exception) -> str:
    if isinstance(e, AuthenticationError):
        return "The Groq API key was rejected. Check `GROQ_API_KEY` in your secrets."
    if isinstance(e, RateLimitError):
        return "Groq rate limit reached. Wait a few seconds and try again, or switch model."
    if isinstance(e, APIConnectionError):
        return "Could not reach Groq. Check your internet connection and try again."
    if isinstance(e, APIStatusError):
        return f"Groq returned an error (HTTP {e.status_code}). Try again or switch model."
    return f"Something went wrong: {e}"


def hf_error(e: Exception) -> str:
    msg = str(e)
    low = msg.lower()
    if "401" in low or "unauthorized" in low or "invalid" in low and "token" in low:
        return "Hugging Face rejected the token. Check `HF_TOKEN` (it needs inference permission)."
    if "402" in low or "credit" in low or "quota" in low:
        return "Your Hugging Face inference credits are used up. Wait for the reset or try another model."
    if "429" in low:
        return "Image service is rate-limited. Wait a moment and try again."
    if "503" in low or "loading" in low:
        return "The image model is warming up. Try again in about a minute."
    return f"Image generation failed: {msg[:300]}"


# ──────────────────────────────────────────────────────────────────────────────
# Session state & conversations
# ──────────────────────────────────────────────────────────────────────────────

def new_chat() -> None:
    cid = uuid.uuid4().hex[:8]
    st.session_state.chats[cid] = {"title": "New chat", "messages": []}
    st.session_state.active = cid
    st.session_state.nav = CHAT


def set_active(cid: str) -> None:
    st.session_state.active = cid
    st.session_state.nav = CHAT


def clear_chat() -> None:
    st.session_state.chats[st.session_state.active]["messages"] = []
    st.session_state.chats[st.session_state.active]["title"] = "New chat"


def delete_chat() -> None:
    st.session_state.chats.pop(st.session_state.active, None)
    if st.session_state.chats:
        st.session_state.active = list(st.session_state.chats)[-1]
    else:
        new_chat()


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("chats", {})
    ss.setdefault("active", None)
    ss.setdefault("nav", CHAT)
    ss.setdefault("docs", {})
    ss.setdefault("doc_outputs", {})
    ss.setdefault("doc_notices", [])
    ss.setdefault("uploader_key", 0)
    ss.setdefault("images", [])
    ss.setdefault("voice_result", None)
    ss.setdefault("last_audio", None)
    if ss.active not in ss.chats:
        new_chat()
        ss.nav = CHAT


def active_chat() -> dict:
    return st.session_state.chats[st.session_state.active]


def chat_markdown(chat: dict) -> str:
    lines = [f"# {chat['title']}", ""]
    for m in chat["messages"]:
        who = "You" if m["role"] == "user" else "Nexa AI"
        lines += [f"**{who}:**", "", m["content"], ""]
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Prompting & model calls
# ──────────────────────────────────────────────────────────────────────────────

def language_rule(lang_choice: str) -> str:
    if lang_choice == "Auto-detect":
        return (
            "Detect the language and script of the user's latest message and reply in the "
            "same language and script (Roman Urdu stays Roman Urdu)."
        )
    name = LANGUAGES[lang_choice][0]
    return (
        f"Always reply in {name}, whatever language the user writes in. Keep the meaning, "
        "names, numbers, code and technical terms accurate."
    )


def system_prompt(lang_choice: str, web_on: bool, doc_context: str = "", voice: bool = False) -> str:
    today = dt.date.today().strftime("%A, %d %B %Y")
    parts = [
        "You are Nexa AI, a friendly and highly capable personal assistant. Give accurate, "
        "well-structured answers, explain complex ideas in simple language with examples, "
        "and use earlier messages in the conversation to resolve references like 'it' or 'that'. "
        "Use Markdown for structure and fenced code blocks for code.",
        f"Today's date is {today}.",
        language_rule(lang_choice),
    ]
    if web_on:
        parts.append(
            "You can search the web. Use it for anything recent, time-sensitive or uncertain "
            "(news, prices, versions, who currently holds a role). Say clearly which facts come "
            "from search and mention the date of the information when you know it. Do not "
            "present old information as current."
        )
    else:
        parts.append(
            "Web search is OFF. Answer historical and general questions from your knowledge. "
            "For questions about current events or anything that may have changed recently, say "
            "that you cannot verify it and suggest turning on Live web search."
        )
    if voice:
        parts.append(
            "This is a spoken conversation: answer in 1-4 short, natural sentences. "
            "No Markdown, lists, tables or code unless explicitly asked."
        )
    if doc_context:
        parts.append(
            "The user uploaded documents. When the question concerns them, answer ONLY from the "
            "excerpts below and say so if the answer is not in them. Mention the document name "
            "when helpful.\n\n<documents>\n" + doc_context + "\n</documents>"
        )
    return "\n\n".join(parts)


def build_messages(chat_msgs: list[dict], sys_prompt: str) -> list[dict]:
    hist = [{"role": m["role"], "content": m["content"]} for m in chat_msgs[-MAX_HISTORY:]]
    return [{"role": "system", "content": sys_prompt}] + hist


def _g(obj, key):
    """Read a key from a dict or an attribute from an object."""
    if obj is None:
        return None
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def extract_sources(message) -> list[dict]:
    sources: list[dict] = []
    seen: set[str] = set()
    for tool in _g(message, "executed_tools") or []:
        results = _g(_g(tool, "search_results"), "results") or []
        for r in results:
            url, title = _g(r, "url"), _g(r, "title")
            if url and url not in seen:
                seen.add(url)
                sources.append({"title": title or url, "url": url})
    return sources[:6]


def _kwargs(model: str, messages: list[dict], max_tokens: int, effort: str, search: bool) -> dict:
    kw = dict(model=model, messages=messages, temperature=0.6, max_completion_tokens=max_tokens)
    if model.startswith("openai/gpt-oss"):
        kw["reasoning_effort"] = effort
    if search and model in SEARCH_MODELS:
        kw["tools"] = [{"type": "browser_search"}]
    return kw


def complete(client: Groq, model: str, messages: list[dict], *, search: bool = False,
             max_tokens: int = 4096, effort: str = "medium") -> tuple[str, list[dict]]:
    resp = client.chat.completions.create(**_kwargs(model, messages, max_tokens, effort, search))
    msg = resp.choices[0].message
    sources = extract_sources(msg) if search else []
    return (msg.content or "").strip(), sources


def stream_chat(client: Groq, model: str, messages: list[dict]):
    stream = client.chat.completions.create(
        **_kwargs(model, messages, 4096, "medium", False), stream=True
    )
    for chunk in stream:
        if chunk.choices:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


# ──────────────────────────────────────────────────────────────────────────────
# Documents
# ──────────────────────────────────────────────────────────────────────────────

def extract_text(uploaded) -> str:
    name, data = uploaded.name.lower(), uploaded.getvalue()
    if name.endswith(".pdf"):
        with fitz.open(stream=data, filetype="pdf") as pdf:
            return "\n\n".join(page.get_text() for page in pdf).strip()
    if name.endswith(".docx"):
        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts).strip()
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return data.decode(enc).strip()
        except UnicodeError:
            continue
    return ""


def chunk_text(text: str, size: int, overlap: int = 0) -> list[str]:
    step = max(size - overlap, 1)
    return [text[i:i + size] for i in range(0, len(text), step)]


def doc_context_for(query: str) -> str:
    """Whole documents if small, otherwise the excerpts most relevant to the query."""
    docs = st.session_state.docs
    if not docs:
        return ""
    if sum(len(d["text"]) for d in docs.values()) <= DOC_FULL_CHARS:
        return "\n\n".join(f"### {n}\n{d['text']}" for n, d in docs.items())

    words = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 2}
    scored = []
    for name, d in docs.items():
        for i, chunk in enumerate(chunk_text(d["text"], 1500, 200)):
            low = chunk.lower()
            scored.append((sum(low.count(w) for w in words), name, i, chunk))
    scored.sort(key=lambda x: -x[0])  # stable: ties keep document order

    picked, used = [], 0
    for _, name, i, chunk in scored:
        if used + len(chunk) > DOC_CONTEXT_CHARS:
            break
        picked.append((name, i, chunk))
        used += len(chunk)
    picked.sort(key=lambda x: (x[0], x[1]))
    return "\n\n".join(f"[{n} — excerpt {i + 1}]\n{c}" for n, i, c in picked)


def summarize(client: Groq, model: str, text: str, mode: str, lang_choice: str) -> str:
    instructions = {
        "short": "Write a short summary of 3-5 sentences.",
        "detailed": "Write a detailed, well-structured summary with headings and bullet points "
                    "covering every major section, argument, figure and conclusion.",
        "points": "Extract the key points as a prioritised bullet list (8-15 bullets), one "
                  "sentence each, including important numbers, names, dates and decisions.",
    }[mode]

    notes, truncated = text, False
    if len(text) > SUMMARY_DIRECT_CHARS:
        parts = chunk_text(text, SUMMARY_PART_CHARS)
        if len(parts) > SUMMARY_MAX_PARTS:
            parts, truncated = parts[:SUMMARY_MAX_PARTS], True
        partials = []
        for i, part in enumerate(parts, 1):
            msgs = [
                {"role": "system", "content": "You condense document sections into dense, factual notes."},
                {"role": "user", "content": f"Condense section {i} of {len(parts)} into compact "
                                            f"notes that keep key facts:\n\n{part}"},
            ]
            partials.append(complete(client, model, msgs, max_tokens=900, effort="low")[0])
        notes = "\n\n".join(partials)

    msgs = [
        {"role": "system", "content": "You are Nexa AI, an expert document analyst. Use only the "
                                      "document content. " + language_rule(lang_choice)},
        {"role": "user", "content": f"{instructions}\n\nDocument content:\n\"\"\"\n{notes}\n\"\"\""},
    ]
    out = complete(client, model, msgs, max_tokens=3000, effort="low")[0]
    if truncated:
        out += "\n\n*Note: this document is very long, so only the first part was analysed.*"
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Speech
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def tts_languages() -> set[str]:
    from gtts.lang import tts_langs
    return set(tts_langs().keys())


def pick_tts_lang(text: str, lang_choice: str, whisper_lang: str | None = None) -> str:
    if lang_choice != "Auto-detect":
        return LANGUAGES[lang_choice][1]
    if whisper_lang and WHISPER_TO_TTS.get(whisper_lang.lower()):
        return WHISPER_TO_TTS[whisper_lang.lower()]
    try:
        from langdetect import detect
        code = {"zh-cn": "zh-CN", "zh-tw": "zh-TW"}.get(detect(text), detect(text))
    except Exception:
        code = "en"
    return code if code in tts_languages() else "en"


def speak(text: str, lang: str) -> bytes:
    clean = re.sub(r"```.*?```", " ", text, flags=re.S)
    clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
    clean = re.sub(r"[*_`#>|~]", "", clean)
    clean = re.sub(r"\s+", " ", clean).strip()[:1500]
    buf = io.BytesIO()
    gTTS(text=clean or "Done.", lang=lang).write_to_fp(buf)
    return buf.getvalue()


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

def render_sidebar() -> dict:
    with st.sidebar:
        st.markdown(
            f'<div class="nx-brand"><img src="{LOGO_URI}" alt="Nexa AI logo">'
            '<div><div class="nx-name">Nexa AI</div>'
            '<div class="nx-tag">Your intelligent assistant</div></div></div>',
            unsafe_allow_html=True,
        )
        st.radio("Navigate", [CHAT, DOCS, IMAGES, VOICE], key="nav", label_visibility="collapsed")
        st.divider()

        lang = st.selectbox("Response language", list(LANGUAGES),
                            help="Auto-detect replies in the language you write in.")
        model = MODELS[st.selectbox("Model", list(MODELS))]
        can_search = model in SEARCH_MODELS
        web = st.toggle(
            "Live web search", value=False, disabled=not can_search,
            help="Uses Groq's built-in browser search for current information. "
                 "Available on GPT-OSS models." if can_search else
                 "Web search is available on the GPT-OSS models only.",
        )
        docs = st.session_state.docs
        use_docs = st.toggle("Answer from my documents", value=True, disabled=not docs,
                             help="Uses documents uploaded on the Documents page.")
        st.divider()

        st.button("＋ New chat", type="primary", on_click=new_chat)
        c1, c2 = st.columns(2)
        c1.button("Clear", on_click=clear_chat, help="Remove all messages from this chat")
        c2.button("Delete", on_click=delete_chat, help="Delete this conversation")

        st.caption("Conversations")
        for cid in reversed(list(st.session_state.chats)[-8:]):
            chat = st.session_state.chats[cid]
            is_active = cid == st.session_state.active
            st.button(("● " if is_active else "") + chat["title"], key=f"chat_{cid}",
                      on_click=set_active, args=(cid,))

        chat = active_chat()
        if chat["messages"]:
            st.download_button("Download chat (.md)", chat_markdown(chat),
                               file_name="nexa-chat.md", mime="text/markdown")

    return {"lang": lang, "model": model, "web": web and can_search,
            "use_docs": use_docs and bool(docs)}


# ──────────────────────────────────────────────────────────────────────────────
# Pages
# ──────────────────────────────────────────────────────────────────────────────

def page_header(title: str, subtitle: str) -> None:
    st.markdown(f'<h2 class="nx-page-title">{title}</h2><p class="nx-page-sub">{subtitle}</p>',
                unsafe_allow_html=True)


def render_sources(sources: list[dict]) -> None:
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for s in sources:
                st.markdown(f"- [{s['title']}]({s['url']})")


def welcome() -> None:
    st.markdown(
        '<div class="nx-hero"><h1>How can I help today?</h1>'
        "<p>Ask anything, in any language. Upload a document, generate an image, "
        "or talk to me with your voice.</p></div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for i, text in enumerate(SUGGESTIONS):
        if cols[i % 2].button(text, key=f"sugg_{i}"):
            st.session_state.pending_prompt = text
            st.rerun()


def page_chat(client: Groq | None, cfg: dict) -> None:
    client = require_client(client)
    chat = active_chat()

    prompt = st.session_state.pop("pending_prompt", None)
    typed = st.chat_input("Message Nexa AI…")
    prompt = typed or prompt

    if not chat["messages"] and not prompt:
        welcome()
    for m in chat["messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("web"):
                st.caption("🌐 Answered with live web search")
            render_sources(m.get("sources", []))

    if cfg["use_docs"]:
        st.caption(f"📄 Using {len(st.session_state.docs)} uploaded document(s) when relevant")

    if not prompt:
        return

    first_message = not chat["messages"]
    chat["messages"].append({"role": "user", "content": prompt})
    if chat["title"] == "New chat":
        chat["title"] = prompt.strip().replace("\n", " ")[:38]
    with st.chat_message("user"):
        st.markdown(prompt)

    context = ""
    if cfg["use_docs"]:
        recent_users = [m["content"] for m in chat["messages"] if m["role"] == "user"][-2:]
        context = doc_context_for(" ".join(recent_users))
    messages = build_messages(chat["messages"], system_prompt(cfg["lang"], cfg["web"], context))

    sources: list[dict] = []
    with st.chat_message("assistant"):
        try:
            if cfg["web"]:
                with st.spinner("Searching the web…"):
                    text, sources = complete(client, cfg["model"], messages, search=True)
                text = text or "I couldn't produce an answer. Please try rephrasing."
                st.markdown(text)
                render_sources(sources)
            else:
                text = st.write_stream(stream_chat(client, cfg["model"], messages))
                text = text or "I couldn't produce an answer. Please try rephrasing."
        except Exception as e:  # noqa: BLE001 — show a readable message instead of a traceback
            st.error(friendly_error(e))
            return

    chat["messages"].append({"role": "assistant", "content": text,
                             "sources": sources, "web": cfg["web"]})
    if first_message:
        st.rerun()  # refresh the sidebar title


def page_documents(client: Groq | None, cfg: dict) -> None:
    page_header("Documents", "Upload PDF, DOCX or TXT files to summarise them or ask questions.")
    ss = st.session_state

    files = st.file_uploader("Upload documents", type=["pdf", "docx", "txt"],
                             accept_multiple_files=True, key=f"uploader_{ss.uploader_key}")
    if files:
        for f in files:
            try:
                text = extract_text(f)
            except Exception as e:  # noqa: BLE001
                ss.doc_notices.append(f"Could not read **{f.name}**: {e}")
                continue
            if not text:
                ss.doc_notices.append(
                    f"**{f.name}** has no extractable text (scanned PDFs need OCR first).")
                continue
            ss.docs[f.name] = {"text": text}
        ss.uploader_key += 1  # clears the uploader; files now live in session state
        st.rerun()

    for note in ss.doc_notices:
        st.warning(note)
    ss.doc_notices.clear()

    if not ss.docs:
        st.info("No documents yet. Upload a file above to get started.")
        return

    client = require_client(client)
    for name in list(ss.docs):
        text = ss.docs[name]["text"]
        with st.container(border=True):
            st.markdown(f"**{name}**  \n{len(text):,} characters · ~{len(text.split()):,} words")
            b1, b2, b3, b4 = st.columns(4)
            mode = None
            if b1.button("Short summary", key=f"s_{name}"):
                mode = "short"
            if b2.button("Detailed summary", key=f"d_{name}"):
                mode = "detailed"
            if b3.button("Key points", key=f"k_{name}"):
                mode = "points"
            if b4.button("Remove", key=f"r_{name}"):
                ss.docs.pop(name)
                ss.doc_outputs.pop(name, None)
                st.rerun()
            if mode:
                with st.spinner("Reading the document…"):
                    try:
                        ss.doc_outputs[name] = {
                            "mode": mode,
                            "text": summarize(client, cfg["model"], text, mode, cfg["lang"]),
                        }
                    except Exception as e:  # noqa: BLE001
                        st.error(friendly_error(e))
            out = ss.doc_outputs.get(name)
            if out:
                st.markdown(out["text"])
                st.download_button("Download", out["text"], file_name=f"{name}-{out['mode']}.txt",
                                   key=f"dl_{name}")

    st.markdown("#### Ask about your documents")
    question = st.text_input("Your question", placeholder="e.g. What deadlines are mentioned?",
                             label_visibility="collapsed")
    if st.button("Ask", type="primary") and question.strip():
        with st.spinner("Searching your documents…"):
            try:
                sys = system_prompt(cfg["lang"], False, doc_context_for(question))
                answer, _ = complete(client, cfg["model"],
                                     [{"role": "system", "content": sys},
                                      {"role": "user", "content": question}],
                                     max_tokens=3000, effort="low")
                st.markdown(answer)
            except Exception as e:  # noqa: BLE001
                st.error(friendly_error(e))
    st.caption("You can also ask follow-up questions in Chat — documents are used automatically.")


def page_images(client: Groq | None, cfg: dict) -> None:
    page_header("Image studio", "Describe what you want to see. Any language works.")
    token = get_secret("HF_TOKEN")
    if not token:
        st.info("Image generation needs a free Hugging Face token. Create one at "
                "https://huggingface.co/settings/tokens (enable *Make calls to Inference "
                "Providers*) and add `HF_TOKEN = \"hf_...\"` to your secrets.")

    prompt = st.text_area("Describe your image", height=110,
                          placeholder="A lighthouse on a cliff at sunset, waves crashing below")
    c1, c2 = st.columns(2)
    style = c1.selectbox("Style", list(STYLES))
    size = c2.selectbox("Size", list(SIZES))
    improve = st.checkbox("Improve my description with AI", value=client is not None,
                          disabled=client is None,
                          help="Translates and expands your text into a detailed English prompt.")

    if st.button("Generate image", type="primary", disabled=not token) and prompt.strip():
        final = prompt.strip()
        with st.spinner("Creating your image…"):
            try:
                if improve and client:
                    final = complete(
                        client, cfg["model"],
                        [{"role": "system", "content": "Rewrite the user's idea as one vivid, detailed "
                          "English image-generation prompt (max 80 words). Output only the prompt."},
                         {"role": "user", "content": final}],
                        max_tokens=400, effort="low")[0] or final
                final += STYLES[style]
                w, h = SIZES[size]
                hf = InferenceClient(token=token)
                img = hf.text_to_image(final, model=get_secret("HF_IMAGE_MODEL") or DEFAULT_IMAGE_MODEL,
                                       width=w, height=h)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                st.session_state.images.insert(0, {"prompt": prompt.strip(), "final": final,
                                                   "png": buf.getvalue()})
            except Exception as e:  # noqa: BLE001
                st.error(friendly_error(e) if isinstance(e, (APIStatusError, APIConnectionError))
                         else hf_error(e))

    if st.session_state.images:
        st.markdown("#### Your images")
        cols = st.columns(2)
        for i, item in enumerate(st.session_state.images[:8]):
            with cols[i % 2]:
                st.image(item["png"], caption=item["prompt"][:90])
                st.download_button("Download PNG", item["png"], file_name=f"nexa-image-{i + 1}.png",
                                   mime="image/png", key=f"img_dl_{i}_{hashlib.md5(item['png'][:2000]).hexdigest()[:6]}")
    elif token:
        st.caption("Generated images will appear here.")


def process_voice(client: Groq, cfg: dict, audio_bytes: bytes) -> None:
    ss = st.session_state
    chat = active_chat()
    with st.status("Listening…", expanded=False) as status:
        try:
            tr = client.audio.transcriptions.create(
                file=("voice.wav", audio_bytes), model=WHISPER_MODEL,
                response_format="verbose_json", temperature=0.0)
            heard = (_g(tr, "text") or "").strip()
            whisper_lang = _g(tr, "language")
            if not heard:
                status.update(label="Nothing heard", state="error")
                st.warning("I couldn't hear anything. Try again closer to the microphone.")
                return

            status.update(label="Thinking…")
            chat["messages"].append({"role": "user", "content": heard})
            if chat["title"] == "New chat":
                chat["title"] = "🎙️ " + heard[:34]
            context = doc_context_for(heard) if cfg["use_docs"] else ""
            messages = build_messages(chat["messages"],
                                      system_prompt(cfg["lang"], cfg["web"], context, voice=True))
            reply, sources = complete(client, cfg["model"], messages, search=cfg["web"],
                                      max_tokens=1500, effort="low")
            reply = reply or "Sorry, I couldn't come up with an answer."
            chat["messages"].append({"role": "assistant", "content": reply,
                                     "sources": sources, "web": cfg["web"]})

            status.update(label="Speaking…")
            audio, tts_error = None, None
            try:
                audio = speak(reply, pick_tts_lang(reply, cfg["lang"], whisper_lang))
            except Exception as e:  # noqa: BLE001 — keep the text answer even if speech fails
                tts_error = f"Speech output failed ({e}). The text reply is still saved in your chat."
            ss.voice_result = {"heard": heard, "reply": reply, "sources": sources,
                               "audio": audio, "tts_error": tts_error, "fresh": True}
            status.update(label="Done", state="complete")
        except Exception as e:  # noqa: BLE001
            status.update(label="Something went wrong", state="error")
            st.error(friendly_error(e))


def page_voice(client: Groq | None, cfg: dict) -> None:
    page_header("Voice assistant", "Record a question and Nexa answers out loud.")
    client = require_client(client)
    ss = st.session_state

    audio = st.audio_input("Tap to record, tap again to stop")
    if audio is not None:
        data = audio.getvalue()
        digest = hashlib.md5(data).hexdigest()
        if digest != ss.last_audio:
            ss.last_audio = digest
            process_voice(client, cfg, data)

    res = ss.voice_result
    if res:
        with st.chat_message("user"):
            st.markdown(res["heard"])
        with st.chat_message("assistant"):
            st.markdown(res["reply"])
            render_sources(res["sources"])
        if res["audio"]:
            st.audio(res["audio"], format="audio/mp3", autoplay=res.get("fresh", False))
        if res["tts_error"]:
            st.warning(res["tts_error"])
        res["fresh"] = False
    st.caption("Speech recognition uses Groq Whisper. Spoken replies use Google text-to-speech, "
               "which supports Urdu, Arabic, Indonesian, English and many other languages. "
               "For Roman Urdu, pick it under *Response language*.")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    init_state()
    inject_css()
    client = get_client()
    cfg = render_sidebar()

    page = st.session_state.nav
    if page == CHAT:
        page_chat(client, cfg)
    elif page == DOCS:
        page_documents(client, cfg)
    elif page == IMAGES:
        page_images(client, cfg)
    else:
        page_voice(client, cfg)


main()
