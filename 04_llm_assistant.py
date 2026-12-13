"""LLM-based reporting over VoiceCare eGeMAPSv02 model estimates.

Offline example:
    python 04_llm_assistant.py --audio test_wav/libri1.wav --dry-run
    python 04_llm_assistant.py --csv voicecare_egemaps_dataset.csv --row-index 0

The default provider is ``mock`` unless an API key is configured. To use a real
provider, pass ``--provider openai`` or ``--provider gemini``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os

try:
    from dotenv import load_dotenv
except ImportError:
    pass
else:
    load_dotenv()

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_MODEL_PATH = Path(__file__).with_name("cognitive_load_model.pkl")
DEFAULT_DECODING_SETTINGS = ((0.0, 1.0), (0.2, 0.9), (0.7, 0.95))
DISCLAIMER = (
    "Research/prototype estimate only. The classifier was trained on RAVDESS "
    "acted-emotion labels mapped to proxy cognitive-load classes; it is not "
    "validated on BESST and does not provide a clinical diagnosis."
)

SYSTEM_PROMPT = """You are VoiceCare's clinical/research reporting assistant.
Use only the numbers, labels, probabilities, and metadata in the supplied
sensory_payload. Do not invent acoustic measurements, context, symptoms,
physiological findings, or medical diagnoses. Treat the predicted class as a
research estimate based on acted-emotion proxy labels, not a measured clinical
state. Explain that model probabilities are classifier outputs, not clinical
certainty. If a value is absent, say it was not supplied rather than inferring it.
Write clearly, concisely, and professionally for clinicians and researchers.
Return exactly these four sections:
1. Executive Assessment
2. Key Acoustic and Model Indicators
3. Confidence, Limitations and Caveats
4. Recommended Next Steps
Include the research/prototype disclaimer and recommend human review and
validation against appropriate data. Do not present this output as a diagnosis."""


@dataclass(frozen=True)
class AgentConfig:
    """Provider and decoding settings for assistant report generation."""

    provider: str = "mock"
    model: str | None = None
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 5000

    def __post_init__(self) -> None:
        if self.provider not in {"openai", "gemini", "mock"}:
            raise ValueError("provider must be 'openai', 'gemini', or 'mock'.")
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be a finite number between 0 and 2.")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError(
                "top_p must be a finite number greater than 0 and at most 1."
            )
        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer.")
        if self.model is not None and not self.model.strip():
            raise ValueError("model must be a non-empty name when provided.")

    @property
    def resolved_model(self) -> str:
        """Return the configured model or the provider's sensible default."""
        if self.model:
            return self.model
        return {
            "openai": "gpt-4o-mini",
            "gemini": "gemini-2.5-flash",
            "mock": "voicecare-offline",
        }[self.provider]


def _default_provider() -> str:
    """Choose an available API provider, falling back explicitly to offline mode."""
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    return "mock"


def _model_feature_names(model: Any) -> list[str]:
    """Return and validate the feature order recorded by the fitted pipeline."""
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None:
        raise ValueError(
            "The loaded model does not expose feature_names_in_; "
            "use a pipeline trained with named eGeMAPSv02 columns."
        )
    names = [str(name) for name in feature_names]
    if not names:
        raise ValueError("The loaded model has no input feature names.")
    return names


def _source_row(source: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert a feature mapping, Series, or one-row DataFrame to plain values."""
    if isinstance(source, Mapping):
        row = dict(source)
    elif hasattr(source, "to_dict"):
        try:
            records = source.to_dict(orient="records")
        except TypeError:
            records = None
        if isinstance(records, list):
            if len(records) != 1:
                raise ValueError(
                    "Feature DataFrame input must contain exactly one row."
                )
            row = dict(records[0])
        else:
            row = dict(source.to_dict())
    else:
        raise TypeError(
            "Features must be supplied as a mapping, pandas Series, or one-row DataFrame."
        )

    metadata_names = {
        "pid",
        "source",
        "dataset",
        "recording_id",
        "filename",
        "file_name",
    }
    metadata = {
        name: _json_safe(row[name])
        for name in metadata_names
        if name in row and row[name] is not None
    }
    return row, metadata


def _json_safe(value: Any) -> Any:
    """Convert common NumPy/Pandas scalar values to strict JSON-compatible values."""
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def _extract_audio_features(audio_path: Path) -> tuple[Any, dict[str, Any]]:
    """Extract functional-level eGeMAPSv02 features from an audio file."""
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path.resolve()}")
    try:
        import librosa
    except ImportError as error:
        raise RuntimeError(
            "Audio input requires librosa. Install it with "
            "'python -m pip install librosa'."
        ) from error
    try:
        import opensmile
    except ImportError as error:
        raise RuntimeError(
            "Audio input requires opensmile. Install it with "
            "'python -m pip install opensmile'."
        ) from error

    try:
        waveform, sample_rate = librosa.load(str(audio_path), sr=None, mono=True)
        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        features = smile.process_signal(waveform, sample_rate)
    except Exception as error:
        raise RuntimeError(
            f"Could not decode or extract eGeMAPSv02 features from {audio_path}: {error}"
        ) from error
    return features, {
        "source": "audio",
        "filename": audio_path.name,
    }


def _numeric_feature(value: Any, feature_name: str) -> float:
    """Convert a feature value to float, preserving missing values for imputation."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return float("nan")
    try:
        import pandas as pd

        if pd.isna(value):
            return float("nan")
    except (ImportError, TypeError, ValueError):
        pass
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Feature {feature_name!r} must be numeric; got {value!r}."
        ) from error
    if math.isinf(number):
        raise ValueError(f"Feature {feature_name!r} cannot be infinite.")
    return number


def _key_acoustic_descriptors(
    features: Mapping[str, float],
) -> dict[str, dict[str, float | None]]:
    """Select interpretable acoustic feature groups when present in the model."""
    feature_groups = {
        "fundamental_frequency_semitones": (
            ("F0semitoneFrom27.5Hz",),
            ("_amean", "_stddevNorm", "_percentile50.0"),
            (),
        ),
        "fundamental_frequency_hz": (
            ("F0final", "F0Hz", "F0frequency"),
            ("_amean", "_stddevNorm", "_percentile50.0"),
            (),
        ),
        "loudness_energy": (
            ("loudness", "equivalentSoundLevel"),
            ("_amean", "_stddevNorm", "_percentile50.0", "_dBp"),
            ("loudnessPeaksPerSec",),
        ),
        "jitter": (("jitter",), ("_amean", "_stddevNorm"), ()),
        "shimmer": (("shimmer",), ("_amean", "_stddevNorm"), ()),
        "harmonics_to_noise": (("HNR",), ("_amean", "_stddevNorm"), ()),
        "spectral_alpha_ratio": (("alphaRatio",), ("_amean", "_stddevNorm"), ()),
        "spectral_slope": (
            ("slopeV", "slopeUV", "spectralSlope"),
            ("_amean",),
            (),
        ),
    }
    descriptors = {}
    for group, (markers, suffixes, exact_names) in feature_groups.items():
        selected = {
            name: _json_safe(value)
            for name, value in features.items()
            if (
                name in exact_names
                or (
                    any(marker.lower() in name.lower() for marker in markers)
                    and name.endswith(suffixes)
                )
            )
        }
        if selected:
            descriptors[group] = selected
    return descriptors


def build_sensory_input(source: Any, model: Any) -> dict[str, Any]:
    """Align eGeMAPSv02 input, infer model probabilities, and build JSON-safe context.

    ``source`` may be an audio path, a feature mapping, a pandas Series, or a
    one-row DataFrame. Audio extraction uses the same OpenSMILE functionals as
    the baseline and backend. Metadata such as ``pid`` is kept out of model
    features and is included only when it is safe, known source metadata.
    """
    feature_names = _model_feature_names(model)
    if isinstance(source, (str, Path)):
        raw_features, metadata = _extract_audio_features(Path(source))
        if hasattr(raw_features, "iloc"):
            raw_features = raw_features.iloc[0]
        raw_features, extracted_metadata = _source_row(raw_features)
        metadata.update(extracted_metadata)
    else:
        raw_features, metadata = _source_row(source)

    missing_features = [name for name in feature_names if name not in raw_features]
    if missing_features:
        raise ValueError(
            "Input is missing model feature(s): "
            f"{missing_features}. Supply a complete eGeMAPSv02 functionals row."
        )

    aligned_values = {
        name: _numeric_feature(raw_features[name], name) for name in feature_names
    }
    try:
        import pandas as pd
    except ImportError as error:
        raise RuntimeError(
            "Model inference requires pandas to preserve the trained feature names. "
            "Install it with 'python -m pip install pandas'."
        ) from error
    aligned_frame = pd.DataFrame([aligned_values], columns=feature_names)

    try:
        prediction = str(model.predict(aligned_frame)[0])
        probabilities = model.predict_proba(aligned_frame)[0]
    except AttributeError as error:
        raise ValueError(
            "The loaded model must expose predict() and predict_proba()."
        ) from error
    except Exception as error:
        raise RuntimeError(f"Model inference failed: {error}") from error

    classes = getattr(model, "classes_", None)
    if classes is None or len(classes) != len(probabilities):
        raise ValueError("Model classes_ do not match its predict_proba() output.")
    probability_map = {
        str(label): float(probability)
        for label, probability in zip(classes, probabilities)
    }
    finite_features = {
        name: value if math.isfinite(value) else float("nan")
        for name, value in aligned_values.items()
    }

    return {
        "model_prediction": prediction,
        "class_probabilities": probability_map,
        "key_acoustic_descriptors": _key_acoustic_descriptors(finite_features),
        "source_metadata": metadata,
        "feature_count": len(feature_names),
        "disclaimer": DISCLAIMER,
    }


def format_user_prompt(sensory_payload: Mapping[str, Any]) -> str:
    """Serialize a sensory payload for a grounded, structured report."""
    payload_json = json.dumps(
        _json_safe(sensory_payload),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    return (
        "Prepare the four-section VoiceCare report requested in your system "
        "instructions. Base every factual statement only on this sensory_payload:\n\n"
        f"{payload_json}"
    )


def _mock_summary(sensory_payload: Mapping[str, Any]) -> str:
    """Produce a deterministic, offline report to verify the reporting workflow."""
    prediction = sensory_payload.get("model_prediction", "not supplied")
    probabilities = sensory_payload.get("class_probabilities", {})
    descriptors = sensory_payload.get("key_acoustic_descriptors", {})
    descriptor_lines = [
        f"- {group}: " + ", ".join(f"{name}={value}" for name, value in values.items())
        for group, values in descriptors.items()
        if values
    ]
    indicators = (
        "\n".join(descriptor_lines)
        or "- No curated acoustic descriptors were supplied."
    )
    return (
        "1. Executive Assessment\n"
        f"The model estimated the proxy class **{prediction}**. This is an "
        "experimental output, not a clinical finding.\n\n"
        "2. Key Acoustic and Model Indicators\n"
        f"- Class probabilities: {json.dumps(probabilities, sort_keys=True)}\n"
        f"{indicators}\n\n"
        "3. Confidence, Limitations and Caveats\n"
        "These probabilities are model outputs, not clinical certainty. The "
        f"baseline uses RAVDESS acted-emotion labels as proxies. {DISCLAIMER}\n\n"
        "4. Recommended Next Steps\n"
        "Review the recording and model output with a qualified human reviewer; "
        "do not use this prototype to make clinical decisions. Validate the "
        "approach on appropriately annotated BESST or clinical data."
    )


def generate_assistant_summary(
    sensory_payload: Mapping[str, Any],
    config: AgentConfig | None = None,
) -> str:
    """Generate a structured report using OpenAI, Gemini, or the offline mock.

    The default is offline mock mode. API packages are imported only when that
    provider is selected, and missing credentials or packages raise actionable
    errors rather than silently returning a mock report.
    """
    selected_config = config or AgentConfig()
    user_prompt = format_user_prompt(sensory_payload)
    if selected_config.provider == "mock":
        return _mock_summary(sensory_payload)

    if selected_config.provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Configure it or use provider='mock' "
                "for an offline report."
            )
        try:
            from openai import OpenAI
        except ImportError as error:
            raise RuntimeError(
                "The OpenAI provider requires the openai package. "
                "Install it with 'python -m pip install openai'."
            ) from error
        response = OpenAI(api_key=api_key).chat.completions.create(
            model=selected_config.resolved_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=selected_config.temperature,
            top_p=selected_config.top_p,
            max_tokens=selected_config.max_tokens,
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("The OpenAI provider returned an empty report.")
        return content

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set GEMINI_API_KEY or GOOGLE_API_KEY. Configure a Gemini key or "
            "use provider='mock' for an offline report."
        )
    try:
        from google import genai
        from google.genai import types
    except ImportError as error:
        raise RuntimeError(
            "The Gemini provider requires google-genai. "
            "Install it with 'python -m pip install google-genai'."
        ) from error
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=selected_config.resolved_model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=selected_config.temperature,
            top_p=selected_config.top_p,
            max_output_tokens=selected_config.max_tokens,
        ),
    )
    content = getattr(response, "text", None)
    if not content:
        raise RuntimeError("The Gemini provider returned an empty report.")
    return content


def run_decoding_experiment(
    sensory_payload: Mapping[str, Any],
    settings: Sequence[tuple[float, float]] = DEFAULT_DECODING_SETTINGS,
    config: AgentConfig | None = None,
    output_path: str | Path = "decoding_experiment.json",
) -> list[dict[str, Any]]:
    """Generate and save reports for multiple temperature/top-p settings."""
    if not settings:
        raise ValueError("At least one (temperature, top_p) setting is required.")
    base_config = config or AgentConfig()
    results = []
    for temperature, top_p in settings:
        experiment_config = replace(
            base_config,
            temperature=temperature,
            top_p=top_p,
        )
        results.append(
            {
                "provider": experiment_config.provider,
                "model": experiment_config.resolved_model,
                "temperature": experiment_config.temperature,
                "top_p": experiment_config.top_p,
                "summary": generate_assistant_summary(
                    sensory_payload,
                    config=experiment_config,
                ),
            }
        )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() == ".json":
        destination.write_text(
            json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    elif destination.suffix.lower() in {".md", ".markdown"}:
        sections = ["# VoiceCare Decoding Experiment"]
        for index, result in enumerate(results, start=1):
            sections.extend(
                [
                    f"## Setting {index}",
                    f"- Provider: {result['provider']}",
                    f"- Model: {result['model']}",
                    f"- Temperature: {result['temperature']}",
                    f"- Top-p: {result['top_p']}",
                    "",
                    result["summary"],
                    "",
                ]
            )
        destination.write_text("\n".join(sections), encoding="utf-8")
    else:
        raise ValueError("Experiment output path must end in .json, .md, or .markdown.")
    return results


def build_sft_training_example(
    sensory_input: Mapping[str, Any],
    structured_clinical_summary: str,
) -> dict[str, list[dict[str, str]]]:
    """Build a chat-format SFT example from reviewed input and target summary.

    SFT should only be considered after collecting appropriately annotated
    BESST/clinical-validation examples with suitable privacy, consent, and
    governance. A curated dataset can teach the model preferred terminology,
    structure, and tone; it cannot establish clinical validity or repair weak
    labels by itself. LoRA can later adapt a base model's style efficiently by
    training small low-rank adapter weights, rather than all model weights.
    Keep held-out participants and an independently reviewed evaluation set,
    and never treat generated text as ground truth. These exports contain
    sensitive input if the caller includes it; store and share them accordingly.
    """
    if not structured_clinical_summary.strip():
        raise ValueError("structured_clinical_summary must not be empty.")
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user_prompt(sensory_input)},
            {"role": "assistant", "content": structured_clinical_summary.strip()},
        ]
    }


def export_sft_dataset(
    examples: Iterable[tuple[Mapping[str, Any], str]],
    output_path: str | Path,
) -> int:
    """Write reviewed sensory-input/summary pairs as JSONL chat examples."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    example_count = 0
    with destination.open("w", encoding="utf-8", newline="\n") as output_file:
        for sensory_input, summary in examples:
            example = build_sft_training_example(sensory_input, summary)
            output_file.write(
                json.dumps(example, ensure_ascii=False, allow_nan=False) + "\n"
            )
            example_count += 1
    return example_count


def _load_csv_row(csv_path: Path, row_index: int) -> dict[str, str]:
    """Read one CSV row by zero-based data-row index."""
    if row_index < 0:
        raise ValueError("--row-index must be zero or greater.")
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path.resolve()}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for index, row in enumerate(reader):
            if index == row_index:
                return dict(row)
    raise IndexError(f"CSV row index {row_index} is out of range for {csv_path}.")


def _load_model(model_path: Path) -> Any:
    """Load a fitted scikit-learn pipeline with joblib."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path.resolve()}. "
            "Run 03_cognitive_load_baseline.py to train it."
        )
    try:
        import joblib
    except ImportError as error:
        raise RuntimeError(
            "Loading the model requires joblib. Install it with "
            "'python -m pip install joblib'."
        ) from error
    try:
        return joblib.load(model_path)
    except Exception as error:
        raise RuntimeError(
            f"Could not load {model_path}: {error}. The model may be incompatible "
            "with the installed scikit-learn version."
        ) from error


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Generate a research/prototype report from VoiceCare estimates."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--audio", type=Path, help="Audio file to analyze.")
    input_group.add_argument("--csv", type=Path, help="Feature CSV to read.")
    parser.add_argument(
        "--row-index",
        type=int,
        default=0,
        help="Zero-based data row when --csv is used (default: 0).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Fitted pipeline path (default: cognitive_load_model.pkl).",
    )
    parser.add_argument(
        "--provider",
        choices=("openai", "gemini", "mock"),
        default=None,
        help="Provider (defaults to an API provider with a key, otherwise mock).",
    )
    parser.add_argument("--model", help="Provider model name.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument(
        "--experiment",
        action="store_true",
        help="Compare the standard decoding settings and save reports.",
    )
    parser.add_argument(
        "--experiment-output",
        type=Path,
        default=Path("decoding_experiment.json"),
        help="Experiment output (.json or .md; default: decoding_experiment.json).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the sensory JSON and exact prompts without calling an LLM.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the assistant CLI."""
    parser = _build_parser()
    arguments = parser.parse_args(argv)
    try:
        model = _load_model(arguments.model_path)
        source = (
            arguments.audio
            if arguments.audio is not None
            else _load_csv_row(arguments.csv, arguments.row_index)
        )
        sensory_payload = build_sensory_input(source, model)
        provider = arguments.provider or _default_provider()
        config = AgentConfig(
            provider=provider,
            model=arguments.model,
            temperature=arguments.temperature,
            top_p=arguments.top_p,
            max_tokens=arguments.max_tokens,
        )
        if arguments.dry_run:
            print("Sensory payload:")
            print(
                json.dumps(
                    sensory_payload, indent=2, ensure_ascii=False, allow_nan=False
                )
            )
            print("\nSystem prompt:")
            print(SYSTEM_PROMPT)
            print("\nUser prompt:")
            print(format_user_prompt(sensory_payload))
            return 0

        if arguments.experiment:
            results = run_decoding_experiment(
                sensory_payload,
                config=config,
                output_path=arguments.experiment_output,
            )
            print(
                f"Saved {len(results)} decoding results to "
                f"{arguments.experiment_output.resolve()}"
            )
            return 0

        print(generate_assistant_summary(sensory_payload, config=config))
        return 0
    except (
        FileNotFoundError,
        IndexError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
