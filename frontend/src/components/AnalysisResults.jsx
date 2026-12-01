import { useEffect, useRef } from "react";

const labels = ["low", "medium", "high"];

function AcousticChart({ series, duration, yUnit, yTop, yBottom, ariaLabel, mode = "line" }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const draw = () => {
      const width = Math.max(canvas.clientWidth, 320);
      const height = 260;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      const context = canvas.getContext("2d");
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      context.clearRect(0, 0, width, height);

      const padding = { top: 28, right: mode === "energy" ? 92 : 24, bottom: 48, left: 78 };
      const plotWidth = width - padding.left - padding.right;
      const plotHeight = height - padding.top - padding.bottom;
      const snap = (value) => Math.round(value) + 0.5;
      const xAt = (index, length) => padding.left + (index / Math.max(length - 1, 1)) * plotWidth;
      const yAt = (value, min, max) => (
        padding.top + plotHeight - ((Number(value) - min) / Math.max(max - min, 1)) * plotHeight
      );
      const drawText = (text, x, y, align = "left") => {
        context.textAlign = align;
        context.textBaseline = "middle";
        context.fillText(text, x, y);
      };
      const drawAxisTitle = (text, x, y, angle) => {
        context.save();
        context.translate(x, y);
        context.rotate(angle);
        drawText(text, 0, 0, "center");
        context.restore();
      };

      context.font = "500 12px DM Mono, monospace";
      context.fillStyle = "#536b80";
      context.strokeStyle = "#d7e2ea";
      context.lineWidth = 1;
      const isEnergy = mode === "energy";
      const waveformMin = -1;
      const waveformMax = 1;
      const rmsValues = (series?.rms ?? []).filter((value) => Number.isFinite(Number(value)));
      const rmsMax = Math.max(...rmsValues, 0);
      const rmsTop = Math.max(0.05, Math.ceil(rmsMax / 0.05) * 0.05);
      const leftMin = isEnergy ? waveformMin : Number(yBottom);
      const leftMax = isEnergy ? waveformMax : Number(yTop);
      const gridValues = [leftMax, (leftMax + leftMin) / 2, leftMin];
      gridValues.forEach((value) => {
        const y = snap(yAt(value, leftMin, leftMax));
        context.beginPath();
        context.moveTo(snap(padding.left), y);
        context.lineTo(snap(width - padding.right), y);
        context.stroke();
        drawText(isEnergy ? Number(value).toFixed(1) : `${value} ${yUnit}`, padding.left - 12, y, "right");
      });
      context.beginPath();
      context.moveTo(snap(padding.left), padding.top);
      context.lineTo(snap(padding.left), height - padding.bottom);
      context.stroke();
      if (isEnergy) {
        context.beginPath();
        context.moveTo(snap(width - padding.right), padding.top);
        context.lineTo(snap(width - padding.right), height - padding.bottom);
        context.stroke();
        for (let index = 0; index <= 6; index += 1) {
          const value = (rmsTop / 6) * index;
          const y = snap(yAt(value, 0, rmsTop));
          drawText(value === 0 ? "0.0" : value.toFixed(2), width - padding.right + 10, y);
        }
        drawAxisTitle("Amplitude", padding.left - 59, padding.top + plotHeight / 2, -Math.PI / 2);
        drawAxisTitle("RMS energy", width - padding.right + 55, padding.top + plotHeight / 2, Math.PI / 2);
      }
      drawText("0 s", padding.left, height - 23);
      drawText(`${duration}s`, width - padding.right, height - 23, "right");
      drawText("time (s)", padding.left + plotWidth / 2, height - 10, "center");

      const drawSeries = (values, min, max, color, lineWidth) => {
        const points = (values ?? []).filter((value) => value != null);
        if (!points.length) return;
        context.beginPath();
        points.forEach((value, index) => {
          const x = snap(xAt(index, points.length));
          const y = snap(yAt(value, min, max));
          index ? context.lineTo(x, y) : context.moveTo(x, y);
        });
        context.strokeStyle = color;
        context.lineWidth = lineWidth;
        context.lineJoin = "round";
        context.lineCap = "round";
        context.stroke();
      };

      if (mode === "energy") {
        drawSeries(series.waveform, waveformMin, waveformMax, "#4682b4", 1);
        drawSeries(series.rms, 0, rmsTop, "#ff8c00", 2.5);
      } else {
        drawSeries(series, Number(yBottom), Number(yTop), "#2e8b57", 2.5);
      }
    };
    draw();
    window.addEventListener("resize", draw);
    return () => window.removeEventListener("resize", draw);
  }, [series, duration, yUnit, yTop, yBottom, mode]);

  return <canvas className="line-chart" ref={canvasRef} role="img" aria-label={ariaLabel} />;
}

function interpolateColor(value, stops) {
  const clamped = Math.max(0, Math.min(1, Number(value) || 0));
  const scaled = clamped * (stops.length - 1);
  const index = Math.min(Math.floor(scaled), stops.length - 2);
  const ratio = scaled - index;
  const start = stops[index];
  const end = stops[index + 1];
  const channel = (offset) => Math.round(start[offset] + (end[offset] - start[offset]) * ratio);
  return `rgb(${channel(0)}, ${channel(1)}, ${channel(2)})`;
}

const magmaStops = [
  [0, 0, 4],
  [59, 15, 112],
  [180, 54, 100],
  [251, 140, 60],
  [252, 253, 191],
];
const coolwarmStops = [
  [59, 76, 192],
  [141, 176, 254],
  [247, 247, 247],
  [244, 165, 130],
  [180, 4, 38],
];

function Heatmap({ values, className, palette }) {
  const cells = (values ?? []).flat();
  if (!cells.length) return <div className="chart-empty">No spectral data available.</div>;
  return (
    <div
      className={`heatmap ${className ?? ""}`}
      style={{ gridTemplateColumns: `repeat(${values[0].length}, 1fr)` }}
      role="img"
      aria-label="Acoustic feature heatmap"
    >
      {cells.map((value, index) => (
        <span key={index} style={{ backgroundColor: interpolateColor(value, palette) }} />
      ))}
    </div>
  );
}

function FeatureCard({ eyebrow, title, description, children, className = "" }) {
  return (
    <article className={`feature-card ${className}`}>
      <div className="feature-heading">
        <div>
          <span className="eyebrow">{eyebrow}</span>
          <h3>{title}</h3>
        </div>
        <span className="feature-info">acoustic view</span>
      </div>
      <p>{description}</p>
      {children}
    </article>
  );
}

export default function AnalysisResults({ result }) {
  if (!result) {
    return (
      <section className="card results-empty">
        <span className="empty-icon">✦</span>
        <h2>Your acoustic story will appear here</h2>
        <p>Upload a voice sample and run an analysis to explore its patterns.</p>
      </section>
    );
  }

  const visualizations = result.visualizations ?? {};
  const hasVisualizations = Object.keys(visualizations).length > 0;
  return (
    <section className="results-section">
      <div className="card result-summary">
        <div className="summary-copy">
          <span className="eyebrow">Analysis result</span>
          <h2 className={`result-label ${result.prediction}`}>
            {result.prediction} <span>cognitive load</span>
          </h2>
          <p>Estimated from the acoustic profile of your recording.</p>
        </div>
        <div className="confidence-badge">
          <strong>{Math.round((result.probabilities?.[result.prediction] ?? 0) * 100)}%</strong>
          <span>confidence</span>
        </div>
        <div className="probabilities">
          {labels.map((label) => {
            const value = (result.probabilities?.[label] ?? 0) * 100;
            return (
              <div className="probability-row" key={label}>
                <div><span>{label}</span><strong>{value.toFixed(1)}%</strong></div>
                <div className="bar"><span className={label} style={{ width: `${value}%` }} /></div>
              </div>
            );
          })}
        </div>
      </div>

      {hasVisualizations && (
        <>
          <div className="results-heading">
            <div>
              <span className="eyebrow">Acoustic profile</span>
              <h2>What your voice is telling us</h2>
            </div>
            <span className="duration">{visualizations.duration ?? 0}s sample</span>
          </div>
          <div className="feature-grid">
            <FeatureCard
              eyebrow="01 / Energy"
              title="Waveform RMS energy"
              description="How the voice intensity rises and falls across the recording."
            >
              <AcousticChart
                series={{ waveform: visualizations.waveform, rms: visualizations.rms }}
                duration={visualizations.duration ?? 0}
                yTop="1"
                yBottom="-1"
                mode="energy"
                ariaLabel="Raw waveform and normalized RMS energy over time"
              />
              <div className="chart-legend"><span className="legend-waveform">Waveform</span><span className="legend-rms">RMS energy</span></div>
            </FeatureCard>
            <FeatureCard
              eyebrow="02 / Pitch"
              title="F0 pitch contour"
              description="The estimated fundamental frequency, shown in a clear time contour."
            >
              <AcousticChart
                series={visualizations.f0}
                duration={visualizations.duration ?? 0}
                yTop={visualizations.f0_max_frequency_hz ?? 500}
                yBottom="0"
                yUnit="Hz"
                ariaLabel="Fundamental frequency over time"
              />
            </FeatureCard>
            <FeatureCard
              eyebrow="03 / Spectrum"
              title="Mel spectrogram"
              description="A visual map of where energy sits across frequencies over time."
              className="wide-feature"
            >
              <div className="heatmap-frame">
                <span className="vertical-label">frequency (kHz)</span>
                <Heatmap values={visualizations.mel} className="mel-heatmap" palette={magmaStops} />
              </div>
              <div className="heatmap-labels"><span>0 kHz</span><span>time (s) · 0 — {visualizations.duration ?? 0}</span><span>{((visualizations.mel_max_frequency_hz ?? 8000) / 1000).toFixed(1)} kHz</span></div>
            </FeatureCard>
            <FeatureCard
              eyebrow="04 / Timbre"
              title="MFCC overview"
              description="A compact fingerprint of the voice's timbre and resonance."
            >
              <div className="heatmap-frame">
                <span className="vertical-label">MFCC coefficient</span>
                <Heatmap values={visualizations.mfcc} className="mfcc-heatmap" palette={coolwarmStops} />
              </div>
              <div className="heatmap-labels"><span>1</span><span>time (s) · 0 — {visualizations.duration ?? 0}</span><span>13</span></div>
            </FeatureCard>
          </div>
        </>
      )}
    </section>
  );
}
