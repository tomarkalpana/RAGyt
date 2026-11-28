# YouTube RAG — Chat with YouTube Videos

A learning project that will let a user ask grounded questions about the transcript of a YouTube video.

## Current phase

**Phase 5 — final verification and documentation** is complete. The app has a React chat interface, transcript-grounded Gemini answers, automated backend tests, setup instructions, and troubleshooting guidance.

## Project layout

```text
RAG/
├── backend/                  # FastAPI server and future RAG services
│   ├── app/
│   │   ├── api/              # Future HTTP route modules
│   │   ├── core/             # Future settings and shared infrastructure
│   │   ├── schemas/          # Future request/response data models
│   │   ├── services/         # Future transcript and RAG logic
│   │   └── main.py           # FastAPI entry point and health route
│   └── pyproject.toml        # Python dependencies and test settings
├── frontend/                 # React + Vite + TypeScript interface
│   └── src/
│       ├── components/       # Future reusable UI components
│       ├── services/         # Future API client functions
│       └── types/            # Future TypeScript data types
├── data/chroma/              # Future local ChromaDB data (ignored by Git)
├── .env.example              # Safe template for required secrets
└── .gitignore                # Files that must stay out of Git
```

## How the RAG flow works

```text
YouTube URL
    ↓
FastAPI validates URL and retrieves captions
    ↓
Transcript is cleaned and split into timestamp-aware chunks
    ↓
Sentence Transformer creates embeddings → ChromaDB stores chunks locally
    ↓
Question retrieves relevant chunks (or ordered chunks for list questions)
    ↓
Gemini answers only from those transcript excerpts
    ↓
React displays the answer and timestamped sources
```

## Prerequisites

- Python 3.11 or newer (the project was tested with Python 3.14).
- Node.js 20 or newer.
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey).
- Internet access for YouTube caption retrieval and Gemini requests.

## Run the backend

From the project root in PowerShell:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install -e ".[dev]"
py -m uvicorn app.main:app --reload --port 8002
```

- `py -m venv .venv` creates an isolated Python environment for backend packages.
- `Activate.ps1` makes that environment active in the current terminal.
- `py -m pip install -e ".[dev]"` installs the backend and its development test tools.
- `py -m uvicorn ... --reload --port 8002` starts FastAPI on port 8002 and reloads it after code changes.

Open `http://127.0.0.1:8002/health` in a browser. A successful response is `{"status":"ok"}`. Interactive API documentation is at `http://127.0.0.1:8002/docs`.

## Test transcript retrieval

Start the backend, open `http://127.0.0.1:8002/docs`, and use `POST /api/videos/ingest` with a public YouTube URL that has captions. For example:

```json
{
  "url": "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
}
```

The endpoint returns the video's public metadata when available, cleaned transcript segments with their start times, and the number of transcript chunks indexed. Re-ingesting a video replaces its previous chunks instead of duplicating them.

## Search indexed transcript chunks

After ingesting a video, use `POST /api/videos/search` in the interactive documentation:

```json
{
  "video_id": "YOUR_VIDEO_ID",
  "question": "What are the main topics?",
  "top_k": 4
}
```

The response contains the most relevant stored chunks, their timestamps, and a distance score. The chat endpoint uses this retrieval step before asking Gemini for a grounded answer.

## Configure Gemini (required for chat answers)

Create a local backend configuration file from the safe template:

```powershell
Copy-Item ..\.env.example .env
```

Open `backend/.env` and replace `your_gemini_api_key_here` with your own Gemini API key. Keep the key private: the file is ignored by Git and is never sent to the frontend.

## Ask a grounded question

After ingesting a video, use `POST /api/videos/chat` in the interactive documentation:

```json
{
  "video_id": "YOUR_VIDEO_ID",
  "question": "What are the main topics?",
  "top_k": 4
}
```

The backend retrieves only chunks belonging to the requested video, then instructs Gemini to use only that evidence. If the retrieved excerpts do not answer the question, Gemini is instructed to say that it cannot find the information in the provided transcript. The response includes the chunks and timestamps used as sources.

## Local model and database files

The first transcript indexing request downloads the `all-MiniLM-L6-v2` Sentence Transformer model once. It runs locally thereafter and creates 384-number embeddings. ChromaDB stores the resulting vector database in `data/chroma/`; that directory is intentionally ignored by Git because it is generated local data.

## API reference

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Confirms the backend is running. |
| `POST /api/videos/ingest` | Validates a URL, retrieves captions, chunks them, and indexes them. |
| `POST /api/videos/search` | Returns matching transcript chunks without generating an answer. |
| `POST /api/videos/chat` | Retrieves transcript evidence and asks Gemini for a grounded answer. |

Interactive API documentation is available at `http://127.0.0.1:8002/docs` while the backend is running.

## Run tests

From the backend folder:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The tests do not call YouTube or Gemini. They use fakes for those external services and verify URL handling, errors, chunking, vector persistence, ordered-list retrieval, grounding prompts, and API route behavior.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| “Cannot reach the backend” in the browser | Start the backend on port 8002 and keep its terminal open. |
| `gemini_not_configured` | Confirm `backend/.env` exists and contains a real `GEMINI_API_KEY` without quotes. |
| Gemini returns a model-not-found error | Use `GEMINI_MODEL=gemini-3.5-flash-lite` in `backend/.env`. |
| “YouTube temporarily blocked transcript retrieval” | Wait a few minutes or try another public captioned video. This is a YouTube-side restriction. |
| “Captions are disabled” or transcript unavailable | Choose another video; the app cannot create a transcript when YouTube provides none. |
| A broad question gives a partial answer | Ask a smaller question, or use clear list wording such as “List all 10 things.” The app retrieves opening chunks for “first” questions and a larger ordered context for “all 10” questions. |

## Known limitations

- Only public YouTube videos with accessible captions can be indexed.
- YouTube may temporarily block repeated transcript requests.
- Answers are limited to retrieved transcript evidence; video visuals and comments are not analyzed.
- The local ChromaDB collection is designed for development on one computer, not multi-user production deployment.

If PowerShell prevents activation because of its script policy, use this one-terminal alternative instead:

```powershell
cd backend
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8002
```

## Run the frontend

Open a second PowerShell terminal from the project root:

```powershell
cd frontend
npm install
npm run dev
```

- `npm install` downloads the frontend packages listed in `package.json`.
- `npm run dev` starts Vite's local development server.

Open the local address displayed by Vite (normally `http://localhost:5173`).

Keep the backend running in its own terminal while using the frontend. The local frontend calls the backend at `http://127.0.0.1:8002`; Gemini keys remain on the backend and are never included in browser requests.

## Use the app

1. Open `http://localhost:5173` after starting both servers.
2. Paste a public YouTube URL for a video with captions, then select **Load video**.
3. Wait for the video card to say that transcript chunks are indexed.
4. Ask a question. The answer appears with expandable transcript sources and timestamps.
5. Select **Change video** whenever you want to start a new conversation with another video.

## Secrets

The application needs a Gemini API key for chat answers. Copy `.env.example` to `backend/.env`, put your own key there, and keep it private. The `.gitignore` prevents that local file from being committed.
