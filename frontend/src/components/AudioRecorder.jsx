import { useEffect, useState } from "react";

export default function AudioRecorder({ onRecordingReady, onRecordingStateChange }) {
  const [audioUrl, setAudioUrl] = useState("");

  useEffect(() => () => {
    if (audioUrl) URL.revokeObjectURL(audioUrl);
  }, [audioUrl]);

  function handleFileChange(event) {
    const [file] = event.target.files;
    if (!file) return;

    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setAudioUrl(URL.createObjectURL(file));
    onRecordingReady(file);
    onRecordingStateChange("");
  }

  return (
    <section className="recorder card">
      <div className="section-heading">
        <div>
          <span className="eyebrow">Voice sample</span>
          <h2>Upload an audio file</h2>
        </div>
      </div>
      <div className="recorder-actions">
        <input
          type="file"
          accept="audio/*"
          onChange={handleFileChange}
          aria-label="Choose an audio file"
        />
        {audioUrl && <audio controls src={audioUrl} aria-label="Selected audio" />}
      </div>
    </section>
  );
}
