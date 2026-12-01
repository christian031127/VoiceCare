"""Extract functional-level eGeMAPS features from a built-in example audio recording."""

from pathlib import Path

import librosa
import pandas as pd

try:
    import opensmile
except ModuleNotFoundError as error:
    raise ModuleNotFoundError(
        "The 'opensmile' package is not installed in this Python environment. "
        "Install it with: python -m pip install opensmile"
    ) from error


OUTPUT_CSV_PATH = Path(__file__).with_name("voicecare_egemaps_baseline.csv")


def main() -> None:
    """Extract eGeMAPS functionals from a built-in librosa sound and save them as a CSV file."""
    # Load a built-in example audio recording using librosa.
    print("Loading built-in audio sample...")
    y, sr = librosa.load(librosa.ex("libri1"), sr=None, mono=True)

    # eGeMAPSv02 is a compact, standardized acoustic feature set.
    # Functionals aggregate frame-level measurements over the recording.
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )

    # process_signal accepts a numpy audio array and sample rate directly in memory,
    # avoiding the need for an external file path.
    features: pd.DataFrame = smile.process_signal(y, sr)
    features.to_csv(OUTPUT_CSV_PATH, index=False)

    print(f"Extracted {features.shape[1]} eGeMAPS features from built-in audio.")
    print(f"Saved {features.shape[0]} row(s) to: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
