import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";

import type { ChatMessage } from "../types/api";

type ChatPanelProps = {
  messages: ChatMessage[];
  loading: boolean;
  onAsk: (question: string) => void;
};

function formatTimestamp(seconds: number) {
  const total = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(total / 60);
  const remaining = total % 60;
  return `${minutes}:${String(remaining).padStart(2, "0")}`;
}

export function ChatPanel({ messages, loading, onAsk }: ChatPanelProps) {
  const [question, setQuestion] = useState("");
  const latestMessage = useRef<HTMLDivElement>(null);

  useEffect(() => {
    latestMessage.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  return (
    <section className="chat-panel" aria-label="Chat with the video">
      <div className="chat-heading">
        <div>
          <p className="eyebrow">Ask the video</p>
          <h2>What would you like to know?</h2>
        </div>
        <span className="grounded-badge">Transcript-grounded</span>
      </div>

      <div className="conversation" aria-live="polite">
        {messages.length === 0 ? (
          <p className="empty-state">Try asking for a summary, a key idea, or an explanation from the video. For a long list, ask one item or section at a time.</p>
        ) : (
          messages.map((message, index) => (
            <div className={`message ${message.role}`} key={message.id} ref={index === messages.length - 1 ? latestMessage : undefined}>
              <p className="message-role">{message.role === "user" ? "You" : "YouTube RAG"}</p>
              <div className="message-text">
                <ReactMarkdown>{normalizeAnswerMarkdown(message.text)}</ReactMarkdown>
              </div>
              {message.sources ? (
                <details className="sources">
                  <summary>Sources ({message.sources.length})</summary>
                  {message.sources.map((source) => (
                    <p key={`${source.chunk_index}-${source.start_seconds}`}>
                      <strong>{formatTimestamp(source.start_seconds)}–{formatTimestamp(source.end_seconds)}</strong>
                      {" · "}{source.text}
                    </p>
                  ))}
                </details>
              ) : null}
            </div>
          ))
        )}
        {loading ? <div className="message assistant loading-message">Reviewing transcript passages and preparing a grounded answer…</div> : null}
      </div>

      <form
        className="question-form"
        onSubmit={(event) => {
          event.preventDefault();
          const trimmedQuestion = question.trim();
          if (!trimmedQuestion || loading) return;
          onAsk(trimmedQuestion);
          setQuestion("");
        }}
      >
        <label className="sr-only" htmlFor="question">Ask a question</label>
        <textarea
          id="question"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="Ask a question about this video…"
          rows={2}
          disabled={loading}
        />
        <button type="submit" disabled={loading || !question.trim()}>Send</button>
      </form>
    </section>
  );
}

function normalizeAnswerMarkdown(text: string) {
  return text
    .replace(/\\([^\w\s])/g, "$1")
    .replace(/&#x20;/gi, " ")
    .replace(/&nbsp;/gi, " ")
    .replace(/\n[ \t]+\n/g, "\n\n");
}
