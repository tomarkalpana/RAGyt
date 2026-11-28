import type { ChatResponse, IngestResponse } from "../types/api";

// Keep the browser pointed at the fresh backend port; VITE_API_BASE_URL can
// still override it for another local setup.
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8002";

type ErrorPayload = {
  detail?: unknown;
  message?: unknown;
  error?: unknown;
};

export class ApiError extends Error {
  constructor(message: string, public readonly status: number) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, body: object): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError("Cannot reach the backend. Make sure it is running on port 8002.", 0);
  }

  const responseText = await response.text();
  let payload: ErrorPayload = {};
  try {
    payload = JSON.parse(responseText) as ErrorPayload;
  } catch {
    // Preserve a useful message if a proxy or server returns plain text.
    payload = { detail: responseText };
  }
  if (!response.ok) {
    const message = getErrorMessage(payload);
    throw new ApiError(message || "The request could not be completed.", response.status);
  }

  return payload as T;
}

function getErrorMessage(payload: ErrorPayload): string | undefined {
  const detail = payload.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const firstError = detail.find(
      (item): item is { msg: string } =>
        typeof item === "object" && item !== null && "msg" in item && typeof item.msg === "string",
    );
    if (firstError) return firstError.msg;
  }
  if (typeof detail === "object" && detail !== null && "message" in detail) {
    const message = detail.message;
    if (typeof message === "string") return message;
  }
  if (typeof payload.message === "string") return payload.message;
  if (typeof payload.error === "string") return payload.error;
  return undefined;
}

export function ingestVideo(url: string): Promise<IngestResponse> {
  return request<IngestResponse>("/api/videos/ingest", { url });
}

export function askVideo(videoId: string, question: string, topK = 12): Promise<ChatResponse> {
  return request<ChatResponse>("/api/videos/chat", {
    video_id: videoId,
    question,
    top_k: topK,
  });
}
