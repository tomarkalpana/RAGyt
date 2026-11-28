export type VideoMetadata = {
  video_id: string;
  canonical_url: string;
  title: string | null;
  author_name: string | null;
  thumbnail_url: string | null;
  metadata_available: boolean;
};

export type Source = {
  text: string;
  start_seconds: number;
  end_seconds: number;
  chunk_index: number;
  distance: number;
};

export type IngestResponse = {
  processing_status: "indexed";
  video: VideoMetadata;
  indexed_chunk_count: number;
};

export type ChatResponse = {
  video_id: string;
  answer: string;
  sources: Source[];
};

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  text: string;
  sources?: Source[];
};
