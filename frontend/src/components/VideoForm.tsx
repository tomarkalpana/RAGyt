type VideoFormProps = {
  url: string;
  loading: boolean;
  onUrlChange: (url: string) => void;
  onSubmit: () => void;
};

export function VideoForm({ url, loading, onUrlChange, onSubmit }: VideoFormProps) {
  return (
    <form
      className="video-form"
      onSubmit={(event) => {
        event.preventDefault();
        onSubmit();
      }}
    >
      <label htmlFor="video-url">YouTube video URL</label>
      <div className="input-row">
        <input
          id="video-url"
          type="url"
          value={url}
          onChange={(event) => onUrlChange(event.target.value)}
          placeholder="https://www.youtube.com/watch?v=..."
          disabled={loading}
          required
        />
        <button type="submit" disabled={loading || !url.trim()}>
          {loading ? "Processing…" : "Load video"}
        </button>
      </div>
      <p className="helper-text">Captions are required. Processing may take a moment for a new video.</p>
    </form>
  );
}
