"""FastAPI application entry point.

Feature-specific API routes will be added in later phases.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.videos import router as videos_router

app = FastAPI(
    title="YouTube RAG API",
    version="0.1.0",
    description="Backend API for chatting with YouTube video transcripts.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(videos_router)


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    """Confirm that the backend process is available."""
    return {"status": "ok"}
