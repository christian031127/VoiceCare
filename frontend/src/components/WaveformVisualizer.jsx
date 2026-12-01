import { useEffect, useRef } from "react";

export default function WaveformVisualizer({ stream, isRecording }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!context) return undefined;
    const width = 720;
    const height = 160;
    const devicePixelRatio = window.devicePixelRatio || 1;
    canvas.width = width * devicePixelRatio;
    canvas.height = height * devicePixelRatio;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    context.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    let animationFrame;
    let audioContext;
    let analyser;
    let source;
    let data;
    if (stream) {
      audioContext = new (window.AudioContext || window.webkitAudioContext)();
      analyser = audioContext.createAnalyser();
      analyser.fftSize = 1024;
      source = audioContext.createMediaStreamSource(stream);
      source.connect(analyser);
      data = new Uint8Array(analyser.fftSize);
      audioContext.resume();
    }
    function draw() {
      context.clearRect(0, 0, width, height);
      context.fillStyle = "#f1f8f7";
      context.fillRect(0, 0, width, height);
      context.strokeStyle = isRecording ? "#0f9f8c" : "#8aa1b5";
      context.lineWidth = 2;
      context.beginPath();
      if (data) analyser.getByteTimeDomainData(data);
      const values = data ?? new Uint8Array(32).fill(128);
      const step = Math.max(1, Math.floor(values.length / width));
      for (let index = 0; index < values.length; index += step) {
        const x = Math.round((index / values.length) * width);
        const y = Math.round((values[index] / 255) * height);
        index ? context.lineTo(x, y) : context.moveTo(x, y);
      }
      context.stroke();
      animationFrame = requestAnimationFrame(draw);
    }
    draw();
    const cleanup = () => {
      cancelAnimationFrame(animationFrame);
      source?.disconnect();
      audioContext?.close();
    };
    return cleanup;
  }, [isRecording, stream]);

  return <canvas className="waveform" ref={canvasRef} width="720" height="160" />;
}
