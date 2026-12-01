import { useState } from "react";
import AudioRecorder from "./components/AudioRecorder";
import AnalysisResults from "./components/AnalysisResults";
import { predictCognitiveLoad } from "./services/api";

export default function App() {
  const [recording, setRecording] = useState(null);
  const [status, setStatus] = useState("");
  const [result, setResult] = useState(null);
  const [isAnalysing, setIsAnalysing] = useState(false);

  async function analyse() {
    if (!recording) return;
    setIsAnalysing(true);
    setStatus("");
    try {
      setResult(await predictCognitiveLoad(recording));
    } catch (error) {
      setStatus(error.message);
    } finally {
      setIsAnalysing(false);
    }
  }

  return (
    <main className="app-shell">
      <header className="hero">
        <span className="brand">VOICECARE</span>
        <span className="status-pill">Acoustic intelligence</span>
        <h1>Understand the voice<br /><em>behind the moment.</em></h1>
        <p>Upload a natural response and receive a transparent cognitive-load estimate from your acoustic profile.</p>
      </header>
      <div className="dashboard">
        <AudioRecorder
          onRecordingReady={setRecording}
          onRecordingStateChange={setStatus}
        />
        <button className="analyse-button" disabled={!recording || isAnalysing} onClick={analyse}>
          {isAnalysing ? "Analysing..." : "Analyse recording"}
        </button>
        {status && <p className="error-message">{status}</p>}
        <AnalysisResults result={result} />
      </div>
    </main>
  );
}
