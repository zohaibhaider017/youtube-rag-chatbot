"""
YouTube Video Chatbot — Streamlit GUI
--------------------------------------
Chat with any YouTube video. Answers are grounded in BOTH:
  1. The video's transcript (what's actually said in the video)
  2. The video's metadata (title, channel, views, likes, upload date, duration, description)

Run with:  streamlit run app.py
"""

import os
import re
import time
from datetime import datetime

import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

try:
    from youtube_transcript_api.proxies import WebshareProxyConfig
    WEBSHARE_AVAILABLE = True
except ImportError:  # older youtube-transcript-api version
    WEBSHARE_AVAILABLE = False

try:
    from google.genai.errors import ClientError
except ImportError:  # older SDK layouts
    ClientError = Exception

try:
    import yt_dlp
    YTDLP_AVAILABLE = True
except ImportError:
    YTDLP_AVAILABLE = False


# ============================================================
# Page setup
# ============================================================
st.set_page_config(page_title="YouTube Video Chatbot", page_icon="🎥", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "chain" not in st.session_state:
    st.session_state.chain = None
if "metadata" not in st.session_state:
    st.session_state.metadata = None
if "video_id" not in st.session_state:
    st.session_state.video_id = None
if "num_chunks" not in st.session_state:
    st.session_state.num_chunks = 0


# ============================================================
# Helper functions
# ============================================================
def extract_video_id(url_or_id: str) -> str:
    """Pull an 11-character YouTube video ID out of a full URL, or return it unchanged
    if the user already pasted a bare ID."""
    url_or_id = url_or_id.strip()

    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",   # watch?v=... or youtu.be/...
        r"^([0-9A-Za-z_-]{11})$",             # bare video ID
    ]
    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)
    return url_or_id  # fall back, let the fetch calls fail loudly if it's wrong


def fetch_metadata(video_id: str) -> dict:
    """Fetch video metadata (title, channel, views, likes, duration, etc.) using yt-dlp.
    No API key needed — yt-dlp reads this straight from the public YouTube page."""
    if not YTDLP_AVAILABLE:
        return {"title": "Unknown", "uploader": "Unknown"}

    url = f"https://www.youtube.com/watch?v={video_id}"
    ydl_opts = {"quiet": True, "skip_download": True, "no_warnings": True}

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    return {
        "title": info.get("title", "Unknown"),
        "uploader": info.get("uploader", "Unknown"),
        "channel": info.get("channel", info.get("uploader", "Unknown")),
        "view_count": info.get("view_count"),
        "like_count": info.get("like_count"),
        "duration_seconds": info.get("duration"),
        "upload_date": info.get("upload_date"),  # format YYYYMMDD
        "description": info.get("description", ""),
        "tags": info.get("tags", []) or [],
        "category": info.get("categories", ["Unknown"])[0] if info.get("categories") else "Unknown",
        "thumbnail": info.get("thumbnail", ""),
    }


def format_duration(seconds):
    if not seconds:
        return "Unknown"
    h, remainder = divmod(int(seconds), 3600)
    m, s = divmod(remainder, 60)
    return f"{h}h {m}m {s}s" if h else f"{m}m {s}s"


def format_date(yyyymmdd):
    if not yyyymmdd or len(yyyymmdd) != 8:
        return "Unknown"
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:]}"


def metadata_to_text(meta: dict) -> str:
    """Turn the metadata dict into a plain-English text block the LLM can read,
    exactly like another chunk of 'transcript'."""
    views = meta.get("view_count")
    likes = meta.get("like_count")
    views_str = f"{views:,}" if isinstance(views, int) else "Unknown"
    likes_str = f"{likes:,}" if isinstance(likes, int) else "Unknown"
    tags = meta.get("tags") or []

    return f"""VIDEO METADATA:
Title: {meta.get('title')}
Channel: {meta.get('channel')}
Views: {views_str}
Likes: {likes_str}
Duration: {format_duration(meta.get('duration_seconds'))}
Upload date: {format_date(meta.get('upload_date'))}
Category: {meta.get('category')}
Tags: {', '.join(tags[:15]) if tags else 'None'}
Description: {meta.get('description', '')[:2000]}
"""


def get_proxy_config():
    """Builds a Webshare proxy config from Streamlit secrets, if configured.
    Returns None when no secrets are set (e.g. running locally) — the app
    still works fine without a proxy for local development, since IP
    blocking is a cloud-deployment problem, not a local one."""
    if not WEBSHARE_AVAILABLE:
        return None
    try:
        username = st.secrets["webshare"]["username"]
        password = st.secrets["webshare"]["password"]
        return WebshareProxyConfig(proxy_username=username, proxy_password=password)
    except Exception:
        return None


def fetch_transcript(video_id: str, languages=("en",), proxy_config=None,
                      max_retries=3, retry_wait=15, status_callback=None) -> str:
    """Fetches the transcript, automatically retrying on 429 rate-limit errors
    (common on Webshare's free proxy tier, since it's a small pool shared by
    every free user). Retries are free — they just cost a bit of wait time —
    so this squeezes as much reliability as possible out of a $0 setup."""
    ytt_api = YouTubeTranscriptApi(proxy_config=proxy_config) if proxy_config else YouTubeTranscriptApi()
    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            fetched = ytt_api.fetch(video_id, languages=list(languages))
            return " ".join(snippet.text for snippet in fetched)
        except (TranscriptsDisabled, NoTranscriptFound):
            raise  # these aren't rate-limit issues — don't retry, fail immediately
        except Exception as e:
            if "429" in str(e) or "too many" in str(e).lower():
                last_error = e
                if attempt < max_retries:
                    if status_callback:
                        status_callback(f"Rate-limited (attempt {attempt}/{max_retries}) — "
                                         f"waiting {retry_wait}s before retrying...")
                    time.sleep(retry_wait)
            else:
                raise  # some other error — don't retry, surface it immediately

    raise last_error


def embed_chunks_with_backoff(chunks, embeddings, batch_size, pause_seconds, progress_bar, status_text):
    """Embed chunks in small batches with automatic retry on rate-limit errors.
    Updates a Streamlit progress bar as it goes."""
    vector_store = None
    i = 0
    total = len(chunks)

    while i < total:
        batch = chunks[i:i + batch_size]
        try:
            if vector_store is None:
                vector_store = FAISS.from_documents(batch, embeddings)
            else:
                vector_store.add_documents(batch)

            i += batch_size
            progress_bar.progress(min(i / total, 1.0))
            status_text.text(f"Embedded {min(i, total)} / {total} chunks...")

            if i < total:
                time.sleep(pause_seconds)

        except ClientError as e:
            if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                status_text.text("Hit a rate limit — waiting 65s and retrying...")
                time.sleep(65)
            else:
                raise
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                status_text.text("Hit a rate limit — waiting 65s and retrying...")
                time.sleep(65)
            else:
                raise

    return vector_store


def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


def format_chat_export(messages, metadata, video_id) -> str:
    """Turns the chat history into a clean Markdown document for download."""
    title = metadata.get("title", "Unknown video") if metadata else "Unknown video"
    channel = metadata.get("channel", "Unknown") if metadata else "Unknown"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        f"# Chat export — {title}",
        f"**Channel:** {channel}  ",
        f"**Video:** https://www.youtube.com/watch?v={video_id}  ",
        f"**Exported:** {timestamp}",
        "",
        "---",
        "",
    ]
    for message in messages:
        speaker = "🧑 You" if message["role"] == "user" else "🤖 Assistant"
        lines.append(f"**{speaker}:**")
        lines.append("")
        lines.append(message["content"])
        lines.append("")
    return "\n".join(lines)


def build_chain(vector_store, metadata_text, llm, k=4):
    """Builds the retrieval-augmented chain. Metadata is ALWAYS included in every
    answer's context (it's short), while transcript chunks are retrieved based on
    similarity to the question."""
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})

    prompt = PromptTemplate(
        template="""
You are a helpful assistant that answers questions about a specific YouTube video.
You have two sources of information below: the video's METADATA (title, channel,
views, likes, duration, description, tags) and relevant TRANSCRIPT excerpts (what
is actually said in the video).

Answer using ONLY the information given below. If the answer isn't in either
source, say you don't know — don't guess or use outside knowledge.

{metadata}

TRANSCRIPT EXCERPTS:
{context}

Question: {question}
""",
        input_variables=["metadata", "context", "question"],
    )

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
        "metadata": RunnableLambda(lambda _: metadata_text),
    })

    parser = StrOutputParser()
    return parallel_chain | prompt | llm | parser


# ============================================================
# Sidebar — setup
# ============================================================
with st.sidebar:
    st.header("⚙️ Setup")

    api_key = st.text_input("Gemini API key", type="password",
                             help="Get a free key at aistudio.google.com/apikey").strip()

    video_url = st.text_input("YouTube URL or video ID", placeholder="https://www.youtube.com/watch?v=...").strip()

    with st.expander("Advanced settings"):
        chunk_size = st.slider("Chunk size (characters)", 500, 3000, 1500, step=100)
        chunk_overlap = st.slider("Chunk overlap", 0, 500, 200, step=50)
        k = st.slider("Chunks retrieved per question", 2, 10, 4)
        batch_size = st.slider("Embedding batch size", 5, 50, 20,
                                help="Lower this if you hit rate-limit (429) errors")
        pause_seconds = st.slider("Pause between embedding batches (s)", 10, 90, 65)
        languages_input = st.text_input("Transcript language codes (comma-separated)", "en")

    load_button = st.button("🚀 Load video", type="primary", use_container_width=True)

    if not YTDLP_AVAILABLE:
        st.warning("yt-dlp isn't installed, so views/likes/duration won't be available. "
                   "Run: pip install yt-dlp")

    # Show what's currently loaded, and let the user switch without restarting the app
    if st.session_state.video_id:
        st.divider()
        current_title = (st.session_state.metadata or {}).get("title", "Unknown")
        st.caption(f"**Currently loaded:** {current_title}")
        if st.button("🔄 Switch video / clear chat", use_container_width=True):
            st.session_state.chain = None
            st.session_state.metadata = None
            st.session_state.video_id = None
            st.session_state.num_chunks = 0
            st.session_state.messages = []
            st.rerun()


# ============================================================
# Load video: fetch transcript + metadata, build vector store + chain
# ============================================================
if load_button:
    if not api_key:
        st.error("Please paste your Gemini API key in the sidebar first.")
    elif not video_url:
        st.error("Please paste a YouTube URL or video ID first.")
    else:
        os.environ["GOOGLE_API_KEY"] = api_key
        video_id = extract_video_id(video_url)
        languages = [lang.strip() for lang in languages_input.split(",") if lang.strip()]

        try:
            with st.spinner("Fetching video metadata..."):
                metadata = fetch_metadata(video_id)

            with st.spinner("Fetching transcript..."):
                proxy_config = get_proxy_config()
                if proxy_config:
                    st.caption("🔒 Routing transcript request through Webshare proxy")
                else:
                    st.caption("⚠️ No proxy configured — fetching directly (no `webshare` secrets found)")
                retry_status = st.empty()
                transcript = fetch_transcript(
                    video_id, languages=languages, proxy_config=proxy_config,
                    status_callback=lambda msg: retry_status.info(msg)
                )
                retry_status.empty()

            splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            chunks = splitter.create_documents([transcript])

            st.info(f"Transcript split into {len(chunks)} chunks. Building searchable index — "
                    f"this may take a few minutes on the free tier.")
            progress_bar = st.progress(0.0)
            status_text = st.empty()

            embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
            vector_store = embed_chunks_with_backoff(
                chunks, embeddings, batch_size, pause_seconds, progress_bar, status_text
            )
            status_text.text("Done embedding!")

            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
            metadata_text = metadata_to_text(metadata)
            chain = build_chain(vector_store, metadata_text, llm, k=k)

            st.session_state.chain = chain
            st.session_state.metadata = metadata
            st.session_state.video_id = video_id
            st.session_state.num_chunks = len(chunks)
            st.session_state.messages = []  # reset chat for the new video

            st.success("Video loaded! Scroll down to chat.")

        except TranscriptsDisabled:
            st.error("This video has no captions available. Try a different video.")
        except NoTranscriptFound:
            st.error(f"No transcript found for language(s) {languages}. "
                     f"Check what languages this video actually has captions in.")
        except Exception as e:
            if "429" in str(e) or "too many" in str(e).lower():
                st.error("This demo runs on a free-tier proxy pool, which is currently rate-limited "
                         "by YouTube (shared across every free Webshare user, not just this app). "
                         "Already retried a few times automatically — try again in a few minutes, "
                         "or clone the repo and run it locally for guaranteed results (see README).")
            elif "RequestBlocked" in str(type(e).__name__) or "IpBlocked" in str(type(e).__name__) or "blocking requests from your IP" in str(e):
                st.error("YouTube is blocking this server's IP from fetching transcripts "
                         "(common on cloud hosting). This app needs a Webshare proxy configured "
                         "in secrets.toml to work reliably when deployed — see the README.")
            else:
                st.error(f"Something went wrong: {e}")


# ============================================================
# Main area — video + metadata + chat
# ============================================================
st.title("🎥 YouTube Video Chatbot")
st.caption("Ask anything about the video's content or its metadata (views, likes, upload date, etc.)")
st.info("ℹ️ This live demo runs on a free-tier proxy, which YouTube occasionally rate-limits "
        "(video metadata still works reliably either way). If transcript loading fails, wait a "
        "couple minutes and retry — or clone the repo and run it locally for guaranteed results.")

if st.session_state.video_id:
    meta = st.session_state.metadata
    col1, col2 = st.columns([1, 1.4])

    with col1:
        st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")

    with col2:
        st.subheader(meta.get("title", "Unknown title"))
        st.write(f"**Channel:** {meta.get('channel', 'Unknown')}")

        m1, m2, m3 = st.columns(3)
        views = meta.get("view_count")
        likes = meta.get("like_count")
        m1.metric("Views", f"{views:,}" if isinstance(views, int) else "Unknown")
        m2.metric("Likes", f"{likes:,}" if isinstance(likes, int) else "Unknown")
        m3.metric("Duration", format_duration(meta.get("duration_seconds")))

        st.write(f"**Uploaded:** {format_date(meta.get('upload_date'))}")
        st.write(f"**Category:** {meta.get('category', 'Unknown')}")

        with st.expander("Full description"):
            st.write(meta.get("description", "No description available."))

    st.caption(f"Indexed {st.session_state.num_chunks} transcript chunks for search.")

    if st.session_state.messages:
        export_text = format_chat_export(st.session_state.messages, meta, st.session_state.video_id)
        st.download_button(
            "⬇️ Export chat history (.md)",
            data=export_text,
            file_name=f"chat_{st.session_state.video_id}_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
            mime="text/markdown",
        )

    st.divider()

    # ---- Chat ----
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask something about this video...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = st.session_state.chain.invoke(question)
                except Exception as e:
                    answer = f"Sorry, something went wrong: {e}"
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})

else:
    st.info("👈 Paste your Gemini API key and a YouTube URL in the sidebar, then click **Load video** to get started.")