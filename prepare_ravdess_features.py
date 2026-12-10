import filecmp
from pathlib import Path

import pandas as pd
import librosa
import opensmile
from tqdm import tqdm


def parse_ravdess_filename(filename):
    """
    RAVDESS filename format: 03-01-05-02-01-01-01.wav
    Parts:
      3: Modality (03 = audio)
      1: Vocal channel (01 = speech)
      5: Emotion (01=neutral, 02=calm, 03=happy, 04=sad, 05=angry, 06=fearful, 07=disgusted, 08=surprised)
      2: Emotional intensity (01=normal, 02=strong)
      1: Statement (01 or 02)
      1: Repetition (01 or 02)
      1: Actor (01 to 24) -> This will be our 'pid'
    """
    parts = Path(filename).stem.split("-")
    if len(parts) != 7:
        return None

    try:
        (
            modality,
            vocal_channel,
            emotion_code,
            intensity,
            statement,
            repetition,
            actor_id,
        ) = (int(part) for part in parts)
    except ValueError:
        return None

    if (
        modality != 3
        or vocal_channel != 1
        or emotion_code not in range(1, 9)
        or intensity not in (1, 2)
        or statement not in (1, 2)
        or repetition not in (1, 2)
        or actor_id not in range(1, 25)
    ):
        return None

    # Map RAVDESS emotions to cognitive load / stress levels for testing our pipeline:
    # Neutral (1) & Calm (2) -> 'low' load/stress
    # Happy (3) & Sad (4) -> 'medium' load/stress
    # Angry (5), Fearful (6), Disgusted (7), Surprised (8) -> 'high' load/stress
    emotion_mapping = {
        1: "low",
        2: "low",
        3: "medium",
        4: "medium",
        5: "high",
        6: "high",
        7: "high",
        8: "high",
    }

    return {"pid": actor_id, "cognitive_load": emotion_mapping.get(emotion_code, "low")}


def main():
    data_dir = Path(__file__).resolve().parent / "dataset_ravdess"
    wav_files = sorted(
        data_dir.rglob("*.wav"), key=lambda path: (len(path.parts), str(path))
    )

    if not wav_files:
        print(
            f"No RAVDESS .wav files found under {data_dir}. "
        )
        return

    recordings = {}
    duplicate_count = 0
    skipped_count = 0
    for wav_path in wav_files:
        meta = parse_ravdess_filename(wav_path.name)
        if not meta:
            skipped_count += 1
            continue

        recording_id = wav_path.name.lower()
        if recording_id in recordings:
            original_path = recordings[recording_id][0]
            if not filecmp.cmp(original_path, wav_path, shallow=False):
                raise ValueError(
                    f"Conflicting audio files share RAVDESS recording name "
                    f"{wav_path.name}: {original_path} and {wav_path}"
                )
            duplicate_count += 1
            continue
        recordings[recording_id] = (wav_path, meta)

    wav_files = list(recordings.values())
    if not wav_files:
        print(f"No valid RAVDESS speech recordings found under {data_dir}.")
        return

    print(f"Found unique RAVDESS speech recordings: {len(wav_files)}")
    print(f"Skipped duplicate recording paths: {duplicate_count}")
    print(f"Skipped non-RAVDESS or non-speech WAV files: {skipped_count}")

    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )

    all_features = []

    print("Extracting eGeMAPS features from RAVDESS audio files...")
    for wav_path, meta in tqdm(wav_files):
        try:
            y, sr = librosa.load(wav_path, sr=None)

            features = smile.process_signal(y, sr)

            features["pid"] = meta["pid"]
            features["cognitive_load"] = meta["cognitive_load"]

            all_features.append(features)
        except Exception as e:
            print(f"Error processing {wav_path}: {e}")

    if all_features:
        final_df = pd.concat(all_features, ignore_index=True)

        cols = ["pid", "cognitive_load"] + [
            c for c in final_df.columns if c not in ["pid", "cognitive_load"]
        ]
        final_df = final_df[cols]

        output_csv = Path(__file__).resolve().parent / "voicecare_egemaps_dataset.csv"
        final_df.to_csv(output_csv, index=False)
        print(
            f"\nSuccessfully created: {output_csv} ({len(final_df)} rows, {final_df.shape[1]} columns)"
        )
        print("You can now run the 03_cognitive_load_baseline.py script!")
    else:
        print("Failed to extract features.")


if __name__ == "__main__":
    main()
