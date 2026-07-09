# 🎥 YouTube Video Chatbot — RAG-Powered Q&A

Chat with any YouTube video. Ask about what's actually said in it, or about its stats (views, likes, upload date) — all answered by a Retrieval-Augmented Generation (RAG) pipeline built from scratch with LangChain, FAISS, and Google Gemini.

**[Add a screenshot of the app here once you have one — e.g. `![App screenshot](screenshot.png)`]**

## What it does

Paste any YouTube URL, and the app:
1. Pulls the video's transcript and metadata (views, likes, duration, description, etc.)
2. Indexes the transcript into a searchable vector database
3. Lets you ask unlimited questions in a chat interface, answered using only what's actually in the video — not the model's general knowledge

This means it won't hallucinate facts about a video it hasn't seen, and it can answer both content questions ("what did the speaker say about X?") and metadata questions ("how many views does this have?") from the same chat.

## How it works — the RAG pipeline

| Stage | What happens |
|---|---|
| **1. Indexing** | Transcript fetched via `youtube-transcript-api` → split into chunks with `RecursiveCharacterTextSplitter` → converted to embeddings (`gemini-embedding-001`) → stored in a FAISS vector index |
| **2. Retrieval** | A similarity-search retriever pulls the top-*k* most relevant transcript chunks for each question |
| **3. Augmentation** | Retrieved chunks + video metadata + the question are combined into one prompt via a `PromptTemplate`, with explicit instructions to answer only from the provided context |
| **4. Generation** | `gemini-2.5-flash` reads the assembled prompt and generates a grounded answer |

Metadata (title, channel, views, likes, duration, upload date, description) is fetched separately via `yt-dlp` and is always included in the prompt context — it isn't retrieved by similarity, since it's short enough to include in full every time.

## Features

- 💬 Persistent chat interface (not one-shot Q&A — full conversation memory)
- 🎯 Dual-context answers: blends transcript retrieval with always-on video metadata
- 📊 Metadata dashboard: views, likes, duration, upload date, category, full description
- 🔁 Rate-limit-safe embedding: automatic batching + retry-with-backoff for Gemini's free tier
- ⬇️ Export any conversation to a Markdown file
- 🔄 Switch videos mid-session without restarting the app
- ⚙️ Fully tunable via sidebar: chunk size, overlap, chunks-per-question, batch size, batch pause, transcript language

## Tech stack

- **App/UI:** Streamlit
- **LLM + Embeddings:** Google Gemini (`gemini-2.5-flash`, `gemini-embedding-001`) via `langchain-google-genai`
- **Orchestration:** LangChain (`RunnableParallel`, `PromptTemplate`, output parsers)
- **Vector store:** FAISS
- **Transcript source:** `youtube-transcript-api`
- **Metadata source:** `yt-dlp` (no YouTube Data API key required)
- **Language:** Python

## Setup

```bash
git clone <your-repo-url>
cd youtube-rag-chatbot
pip install -r requirements.txt
streamlit run app.py
```

You'll need a free Gemini API key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey) — no credit card required.

## Usage

1. Paste your Gemini API key into the sidebar
2. Paste a YouTube URL (or bare video ID)
3. Click **Load video** and wait for indexing to finish (progress bar shown live)
4. Ask anything in the chat — content or metadata questions both work
5. Export the conversation anytime, or switch to a new video without restarting

## Known limitations

- The video must have captions available (manual or auto-generated) — the app will show a clear error if not
- **The public deployed demo runs on Webshare's free-tier proxy** (needed because YouTube blocks most cloud-hosting IPs from fetching transcripts directly). This free tier is a small pool shared by every Webshare free user, so it can get rate-limited by YouTube — the app automatically retries a few times, and usually recovers within a few minutes if it does happen. Video metadata (views, likes, title, etc.) isn't affected by this and works reliably regardless. **Running the app locally sidesteps this entirely** — no proxy is needed off cloud infrastructure, so it works every time.
- Gemini's free tier has rate limits, so long transcripts (400+ chunks) can take several minutes to fully index
- Answer quality depends on transcript quality — auto-generated captions occasionally contain errors
- Metadata fetch depends on `yt-dlp` keeping pace with YouTube's page structure; if YouTube changes something, metadata fields may briefly return "Unknown" until `yt-dlp` is updated

## Possible next steps

- Show which transcript timestamp each answer's source chunk came from
- Support multiple videos/playlists in a single session for cross-video Q&A
- Swap in a local/open-source embeddings model to remove API rate limits entirely
- Deploy publicly (e.g. Streamlit Community Cloud) with per-user key input

## What this project demonstrates

Hands-on implementation of all four RAG stages (indexing, retrieval, augmentation, generation), practical handling of real-world API constraints (rate limits, quota errors, breaking library version changes), and prompt design aimed at reducing hallucination by strictly grounding answers in retrieved context.

---

Built by Zohaib — final-year IT student, self-taught MERN stack developer.