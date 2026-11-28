import { useState } from "react";

import { ChatPanel } from "./components/ChatPanel";
import { VideoCard } from "./components/VideoCard";
import { VideoForm } from "./components/VideoForm";
import { ApiError, askVideo, ingestVideo } from "./services/api";
import type { ChatMessage, VideoMetadata } from "./types/api";

function App() {
  const [url, setUrl] = useState("");
  const [video, setVideo] = useState<VideoMetadata | null>(null);
  const [indexedChunkCount, setIndexedChunkCount] = useState(0);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loadingVideo, setLoadingVideo] = useState(false);
  const [loadingAnswer, setLoadingAnswer] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleLoadVideo = async () => {
    setLoadingVideo(true);
    setError(null);
    try {
      const response = await ingestVideo(url.trim());
      setVideo(response.video);
      setIndexedChunkCount(response.indexed_chunk_count);
      setMessages([]);
    } catch (caughtError) {
      setError(toMessage(caughtError));
    } finally {
      setLoadingVideo(false);
    }
  };

  const handleAsk = async (question: string) => {
    if (!video) return;
    setLoadingAnswer(true);
    setError(null);
    const userMessage: ChatMessage = { id: crypto.randomUUID(), role: "user", text: question };
    setMessages((current) => [...current, userMessage]);

    try {
      const response = await askVideo(video.video_id, question);
      setMessages((current) => [
        ...current,
        { id: crypto.randomUUID(), role: "assistant", text: response.answer, sources: response.sources },
      ]);
    } catch (caughtError) {
      setError(toMessage(caughtError));
    } finally {
      setLoadingAnswer(false);
    }
  };

  const resetVideo = () => {
    setVideo(null);
    setMessages([]);
    setError(null);
  };

  return (
    <main className="app-shell">
      <header className="hero">
        <p className="eyebrow">YouTube RAG</p>
        <h1>Chat with the ideas inside a YouTube video.</h1>
        <p className="hero-copy">Add a captioned video, then ask questions answered from its transcript.</p>
      </header>

      {!video ? <VideoForm url={url} loading={loadingVideo} onUrlChange={setUrl} onSubmit={handleLoadVideo} /> : null}
      {video ? <VideoCard video={video} indexedChunkCount={indexedChunkCount} onReset={resetVideo} /> : null}
      {video ? <ChatPanel messages={messages} loading={loadingAnswer} onAsk={handleAsk} /> : null}
      {error ? <div className="error-banner" role="alert">{error}</div> : null}
    </main>
  );
}

function toMessage(error: unknown) {
  if (error instanceof ApiError) return error.message;
  return "Something went wrong. Please try again.";
}

export default App;
