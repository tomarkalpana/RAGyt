import type { VideoMetadata } from "../types/api";

type VideoCardProps = {
  video: VideoMetadata;
  indexedChunkCount: number;
  onReset: () => void;
};

export function VideoCard({ video, indexedChunkCount, onReset }: VideoCardProps) {
  return (
    <section className="video-card" aria-label="Loaded video">
      {video.thumbnail_url ? <img src={video.thumbnail_url} alt="Video thumbnail" /> : null}
      <div className="video-details">
        <p className="eyebrow">Video ready</p>
        <h2>{video.title ?? "YouTube video"}</h2>
        {video.author_name ? <p>{video.author_name}</p> : null}
        <p className="chunk-status">{indexedChunkCount} transcript chunks indexed</p>
      </div>
      <button className="text-button" type="button" onClick={onReset}>
        Change video
      </button>
    </section>
  );
}
