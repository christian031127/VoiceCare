"""FastAPI service for cognitive-load inference from browser audio recordings."""

from io import BytesIO
from pathlib import Path
import tempfile
import traceback
from typing import Any

try:
    import joblib
except Exception as error:
    joblib = None
    print(f"[startup] Could not import joblib: {error}")
    traceback.print_exc()

try:
    import librosa
except Exception as error:
    librosa = None
    print(f"[startup] Could not import librosa: {error}")
    traceback.print_exc()

import numpy as np
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa.display
except Exception as error:
    plt = None
    print(f"[startup] Could not initialize Matplotlib plotting: {error}")
    traceback.print_exc()

try:
    import opensmile
except Exception as error:
    opensmile = None
    print(f"[startup] Could not import opensmile: {error}")
    traceback.print_exc()
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "cognitive_load_model.pkl"
CLASS_NAMES = ("low", "medium", "high")

model: Any | None = None
smile: Any | None = None
initialization_error: str | None = None


def report_initialization_error(message: str, error: Exception | None = None) -> None:
    """Record a startup failure while keeping the API available for diagnostics."""
    global initialization_error
    initialization_error = message
    print(f"[startup] ERROR: {message}")
    if error is not None:
        traceback.print_exception(type(error), error, error.__traceback__)


def initialize_runtime() -> None:
    """Load the model and initialize OpenSMILE without preventing API startup."""
    global initialization_error, model, smile

    if not MODEL_PATH.is_file():
        report_initialization_error(
            f"Trained model not found at {MODEL_PATH}. "
            "Run 03_cognitive_load_baseline.py to retrain it."
        )
        return

    if joblib is None:
        report_initialization_error(
            "The joblib dependency is unavailable, so the trained model cannot be loaded. "
            "Install backend/requirements.txt and run 03_cognitive_load_baseline.py."
        )
        return

    if librosa is None:
        report_initialization_error(
            "The librosa dependency is unavailable, so audio cannot be decoded. "
            "Install backend/requirements.txt before using the prediction endpoint."
        )
        return

    try:
        model = joblib.load(MODEL_PATH)
    except Exception as error:
        report_initialization_error(
            f"Could not load {MODEL_PATH.name}: {error}. The model may be incompatible "
            "with the installed scikit-learn version. Run "
            "03_cognitive_load_baseline.py to retrain the model in this environment.",
            error,
        )
        return

    if opensmile is None:
        report_initialization_error(
            "The opensmile dependency is unavailable. Install backend/requirements.txt "
            "before using the prediction endpoint."
        )
        return

    try:
        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    except Exception as error:
        report_initialization_error(
            f"Could not initialize OpenSMILE: {error}. Verify the opensmile installation "
            "and the native OpenSMILE runtime, then reinstall backend/requirements.txt.",
            error,
        )


initialize_runtime()

app = FastAPI(title="VoiceCare Cognitive Load API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_audio(audio_path: Path) -> tuple[np.ndarray, int]:
    """Decode an audio file into a mono waveform."""
    try:
        audio, sample_rate = librosa.load(str(audio_path), sr=None, mono=True)
    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode audio: {error}",
        ) from error
    return audio, sample_rate


def extract_features(audio: np.ndarray, sample_rate: int) -> Any:
    """Return eGeMAPS columns in training order."""
    if model is None or smile is None:
        raise HTTPException(
            status_code=503,
            detail=initialization_error or "The acoustic analysis runtime is not ready.",
        )
    try:
        features = smile.process_signal(audio, sample_rate)
    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not extract acoustic features: {error}",
        ) from error

    expected_columns = getattr(model, "feature_names_in_", None)
    if expected_columns is None:
        raise HTTPException(
            status_code=500, detail="Saved model does not contain feature names."
        )
    missing_columns = set(expected_columns).difference(features.columns)
    if missing_columns:
        raise HTTPException(
            status_code=500,
            detail=f"Extracted audio is missing model features: {sorted(missing_columns)}",
        )
    return features.loc[:, expected_columns]


def downsample(values: np.ndarray, size: int) -> list[float]:
    """Reduce a one-dimensional feature contour to a predictable response size."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0:
        return []
    indices = np.linspace(0, values.size - 1, min(size, values.size)).astype(int)
    return [float(value) if np.isfinite(value) else None for value in values[indices]]


def extract_visualizations(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Create compact, JSON-safe acoustic data for the results visualizations."""
    n_fft = 1024
    hop_length = 512
    rms = librosa.feature.rms(y=audio, frame_length=n_fft, hop_length=hop_length)[0]
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=32,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = np.clip((mel_db + 80) / 80, 0, 1)
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=13,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    mfcc_min, mfcc_max = np.nanmin(mfcc), np.nanmax(mfcc)
    mfcc_normalized = (mfcc - mfcc_min) / max(mfcc_max - mfcc_min, 1e-8)
    peak_amplitude = max(float(np.max(np.abs(audio))), 1e-8)
    normalized_audio = audio / peak_amplitude
    normalized_rms = rms / peak_amplitude
    f0 = librosa.yin(
        audio,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sample_rate,
        frame_length=n_fft,
        hop_length=hop_length,
    )
    finite_f0 = f0[np.isfinite(f0)]
    f0_max_frequency_hz = (
        int(np.ceil(float(np.max(finite_f0)) / 100) * 100)
        if finite_f0.size
        else 500
    )

    frame_count = min(120, rms.size)
    frame_indices = np.linspace(0, max(rms.size - 1, 0), frame_count).astype(int)
    return {
        "waveform": downsample(normalized_audio, 1200),
        "rms": downsample(normalized_rms, 120),
        "f0": downsample(f0, 120),
        "f0_max_frequency_hz": f0_max_frequency_hz,
        "mel": mel_db[:, frame_indices].round(4).tolist(),
        "mfcc": mfcc_normalized[:, frame_indices].round(4).tolist(),
        "duration": round(float(audio.size / sample_rate), 2) if sample_rate else 0,
        "sample_rate": sample_rate,
        "mel_max_frequency_hz": round(sample_rate / 2),
    }


def create_waveform_rms_plot(audio: np.ndarray, sample_rate: int) -> BytesIO:
    """Render the waveform and RMS energy on synchronized dual y-axes."""
    if plt is None:
        raise HTTPException(
            status_code=503,
            detail="Matplotlib plotting is unavailable. Install backend/requirements.txt.",
        )

    n_fft = 1024
    hop_length = 512
    rms = librosa.feature.rms(y=audio, frame_length=n_fft, hop_length=hop_length)[0]
    rms_times = librosa.times_like(rms, sr=sample_rate, hop_length=hop_length)

    figure, waveform_axis = plt.subplots(figsize=(14, 4))
    librosa.display.waveshow(
        audio,
        sr=sample_rate,
        ax=waveform_axis,
        color="steelblue",
        alpha=0.9,
        label="Waveform",
    )
    waveform_axis.set_xlabel("Time (seconds)")
    waveform_axis.set_ylabel("Amplitude")
    waveform_axis.grid(alpha=0.25)

    rms_axis = waveform_axis.twinx()
    rms_axis.plot(
        rms_times,
        rms,
        color="darkorange",
        linewidth=2,
        label="RMS energy",
    )
    rms_axis.set_ylabel("RMS energy", color="darkorange")
    rms_axis.tick_params(axis="y", labelcolor="darkorange")

    waveform_lines, waveform_labels = waveform_axis.get_legend_handles_labels()
    rms_lines, rms_labels = rms_axis.get_legend_handles_labels()
    waveform_axis.legend(
        waveform_lines + rms_lines,
        waveform_labels + rms_labels,
        loc="upper right",
    )
    figure.tight_layout()

    image = BytesIO()
    figure.savefig(image, format="png", dpi=150)
    plt.close(figure)
    image.seek(0)
    return image


@app.get("/")
def root() -> dict[str, str]:
    """Return a welcome message for the API root."""
    return {"message": "VoiceCare API is running"}


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the model-backed API is ready."""
    return {"status": "ok" if initialization_error is None else "degraded"}


@app.post("/visualizations/waveform-rms")
async def waveform_rms_plot(file: UploadFile = File(...)) -> StreamingResponse:
    """Return a notebook-style dual-axis waveform and RMS energy plot."""
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="The uploaded audio file is empty.")

    suffix = Path(file.filename or ".webm").suffix.lower() or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
        temporary_file.write(audio_bytes)
        temporary_path = Path(temporary_file.name)

    try:
        audio, sample_rate = load_audio(temporary_path)
        return StreamingResponse(
            create_waveform_rms_plot(audio, sample_rate),
            media_type="image/png",
        )
    finally:
        temporary_path.unlink(missing_ok=True)


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    """Predict cognitive load from an uploaded audio file without content-type restrictions."""
    if initialization_error is not None:
        raise HTTPException(status_code=503, detail=initialization_error)

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="The uploaded audio file is empty.")

    filename_suffix = Path(file.filename or "").suffix.lower()
    suffix = (
        filename_suffix
        if filename_suffix in {".wav", ".webm", ".ogg", ".mp3", ".m4a"}
        else ".webm"
    )

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
        temporary_file.write(audio_bytes)
        temporary_path = Path(temporary_file.name)

    try:
        audio, sample_rate = load_audio(temporary_path)
        features = extract_features(audio, sample_rate)
        prediction = str(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]
        classes = getattr(model, "classes_", CLASS_NAMES)

        return {
            "prediction": prediction,
            "probabilities": {
                str(label): float(probability)
                for label, probability in zip(classes, np.asarray(probabilities))
            },
            "visualizations": extract_visualizations(audio, sample_rate),
        }
    finally:
        temporary_path.unlink(missing_ok=True)
