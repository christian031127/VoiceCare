# VoiceCare

VoiceCare is a university project prototype for exploring speech acoustics and estimating cognitive-load-related classes from an audio sample. It combines an eGeMAPS feature-extraction and model-evaluation pipeline with a FastAPI inference service and a React interface for uploading audio and viewing its acoustic profile.

> **Scope and interpretation.** The project is motivated by literature around BESST and speech-based cognitive-load assessment, but the current baseline is not trained on BESST. Its experiments use acted emotional speech from RAVDESS and map emotion labels to `low`, `medium`, and `high` categories as a proxy. RAVDESS does not provide direct cognitive-load or stress measurements, so this mapping validates the feature, evaluation, and application pipeline only; it is not a clinical measure, a validated cognitive-load label, or a diagnosis of stress.

## Project Overview and Methodological Context

The workflow has three parts:

1. **Explore speech acoustics.** A notebook examines a waveform, short-time RMS energy, Mel spectrogram, MFCCs, and fundamental frequency.
2. **Build a compact baseline dataset.** OpenSMILE extracts eGeMAPSv02 functionals from RAVDESS audio. RAVDESS actor IDs are kept as participant groups so that evaluation can hold out speakers.
3. **Run an interactive demo.** A browser uploads an audio file to the API. The API extracts the same eGeMAPSv02 functionals used in training, returns a predicted class and class probabilities, and supplies acoustic data for the interface's visualizations.

The current checked-in feature dataset has **1,440 recordings, 88 numeric acoustic features per recording, and 24 participant IDs**. The labels are proxies derived from acted emotions, not directly measured cognitive load or stress. Results should therefore be interpreted as a pipeline-validation baseline on this dataset only.

## Repository Structure

```text
VoiceCare/
├── 01_speech_processing.ipynb
├── 02_egemaps_extraction.py
├── 03_cognitive_load_baseline.py
├── 04_llm_assistant.py
├── prepare_ravdess_features.py
├── run.py
├── cognitive_load_model.pkl
├── voicecare_egemaps_baseline.csv
├── voicecare_egemaps_dataset.csv
├── dataset_ravdess/                 # Local data
├── test_wav/
│   └── libri1.wav
├── binary/
│   ├── Logistic Regression_binary_confusion_matrix.png
│   ├── SVM_binary_confusion_matrix.png
│   └── Random Forest_binary_confusion_matrix.png
├── three_class/
│   ├── Logistic Regression_three_class_confusion_matrix.png
│   ├── SVM_three_class_confusion_matrix.png
│   └── Random Forest_three_class_confusion_matrix.png
├── backend/
│   ├── __init__.py
│   ├── main.py
│   └── requirements.txt
└── frontend/
    ├── package.json
    ├── package-lock.json
    ├── index.html
    └── src/
        ├── main.jsx
        ├── App.jsx
        ├── styles.css
        ├── services/api.js
        └── components/
            ├── AudioRecorder.jsx
            ├── AnalysisResults.jsx
            └── WaveformVisualizer.jsx
```

### Root scripts, data, and model artifacts

| File or folder | Purpose, inputs, outputs, and key behavior |
|---|---|
| `01_speech_processing.ipynb` | Exploratory single-recording notebook. Loads a mono audio signal using `librosa` (defaults to the `libri1` example), reports duration/sample rate/sample count, and plots waveform with RMS energy, a Mel spectrogram, MFCCs, and \(F_0\) using `librosa.pyin`. It also forms a small table of time, RMS, \(F_0\), and the first MFCC. Set `AUDIO_FILE_PATH` in the notebook to analyze a different recording; `test_wav/libri1.wav` is included as a local example. These plots describe acoustic properties and are not a classifier or diagnosis. |
| `02_egemaps_extraction.py` | One-sample extraction check. Loads librosa's built-in `libri1` example, processes the in-memory waveform with OpenSMILE `eGeMAPSv02` at `Functionals` level, and writes one row with 88 features to `voicecare_egemaps_baseline.csv`. It does not process RAVDESS files. |
| `prepare_ravdess_features.py` | Dataset builder. Recursively searches `dataset_ravdess/` next to the script for WAV files, accepts valid RAVDESS audio speech filenames, and deduplicates repeated paths by recording filename before extraction. A repeated filename with different audio bytes is an error. It loads each unique recording with librosa, extracts 88 OpenSMILE eGeMAPSv02 functionals, preserves the actor number as `pid`, and adds the emotion-derived `cognitive_load` proxy before writing `voicecare_egemaps_dataset.csv`. Distinct filenames remain distinct recordings even if their audio bytes match. |
| `03_cognitive_load_baseline.py` | Training and grouped evaluation. `load_dataset` reads the dataset, filters the configured class set, selects numeric acoustic features, and returns feature, label, and speaker-group data. `build_models` creates fold-safe imputation/scaling pipelines for three classifiers. `evaluate_models` creates grouped out-of-fold predictions, prints metrics, and saves confusion matrices under the active task folder. `train_and_save_best_model` selects the classifier with the highest macro F1 and refits it on all selected samples, saving `cognitive_load_model.pkl`. The current `TASK_TYPE` is `three_class`; supported values are `binary` and `three_class`. |
| `04_llm_assistant.py` | Optional reporting layer. Aligns audio or an existing feature row to the saved model's eGeMAPSv02 columns, reports its prediction and class probabilities with selected acoustic descriptors, and generates a structured report using OpenAI, Gemini, or an offline mock. Includes decoding experiments and JSONL chat-format SFT export helpers. |
| `run.py` | Development launcher and process supervisor. If `cognitive_load_model.pkl` is missing, it runs `03_cognitive_load_baseline.py`; it then reuses a responding backend or starts Uvicorn at `127.0.0.1:8000`, starts the Vite frontend at `127.0.0.1:5173`, monitors both processes, and stops processes it started when interrupted with Ctrl+C. It does not extract the dataset or install either Python or npm dependencies. |
| `cognitive_load_model.pkl` | Serialized fitted scikit-learn pipeline used for API inference. The current artifact is a Logistic Regression pipeline with median imputation and standardization, fitted for the three classes `high`, `low`, and `medium`. It is a model artifact, not source code. |
| `voicecare_egemaps_baseline.csv` | One-row, 88-column eGeMAPSv02 `Functionals` output from the built-in `libri1` example. It is the output of `02_egemaps_extraction.py`, not the RAVDESS training set. |
| `voicecare_egemaps_dataset.csv` | Current training/evaluation table: 1,440 rows and 90 columns (the `pid` and `cognitive_load` metadata columns plus 88 numeric features). Its label counts are `low`: 288, `medium`: 384, and `high`: 768, across 24 participant IDs (60 recordings each). |
| `dataset_ravdess/` | Local RAVDESS actor audio directory used as the input to the feature-preparation script. It is listed in `.gitignore`, so the raw audio is not part of the tracked project files. The script scans this folder recursively, ignores non-speech/non-RAVDESS filenames, and skips repeated paths for the same recording filename. |
| `test_wav/libri1.wav` | Local example audio file, useful for notebook exploration and manual API upload. It is not a RAVDESS-labeled training sample. |
| `.gitignore` | Excludes virtual environments, generated frontend dependencies/build output, local environment files, and `dataset_ravdess/` raw audio. |

### Backend

| File | Purpose and main functions |
|---|---|
| `backend/main.py` | FastAPI application. At import time, `initialize_runtime` loads `cognitive_load_model.pkl` and initializes OpenSMILE. `extract_features` extracts functionals and orders them to match the model's training feature names; `extract_visualizations` returns compact waveform, RMS, \(F_0\), Mel, MFCC, duration, and sample-rate data for the UI. The `/predict` endpoint returns the class, probabilities, and visualizations. `/visualizations/waveform-rms` creates and streams a PNG waveform/RMS plot. The root and health routes provide simple service status responses. |
| `backend/requirements.txt` | Declares backend runtime dependencies: FastAPI, Uvicorn, joblib, librosa, OpenSMILE, NumPy, Matplotlib, scikit-learn, and `python-multipart`. The root data-preparation and notebook workflows also use pandas and tqdm (and Jupyter to open/run the notebook). |
| `backend/__init__.py` | Marks `backend` as a Python package for imports such as `backend.main:app`. |

#### API endpoints

All upload endpoints accept a multipart form field named `file`.

| Method and path | Behavior |
|---|---|
| `GET /` | Returns `{"message": "VoiceCare API is running"}`. |
| `GET /health` | Returns status `ok` when runtime initialization succeeded, or `degraded` otherwise. |
| `POST /predict` | Decodes the uploaded audio, extracts the model's expected eGeMAPS features, and returns `prediction`, per-class `probabilities`, and `visualizations`. Empty or undecodable audio returns an HTTP error; unavailable model/runtime returns service unavailable. |
| `POST /visualizations/waveform-rms` | Decodes an uploaded audio file and returns a PNG with waveform amplitude and RMS energy on synchronized axes. |

The API is configured with permissive CORS for the development interface. Prediction uploads are handled without requiring a specific content type; the code recognizes `.wav`, `.webm`, `.ogg`, `.mp3`, and `.m4a` filename suffixes when creating a temporary file.

### Frontend

The frontend is a React 18 application built and served by Vite. Its current workflow is **file upload and playback**, followed by an explicit analysis action; the UI does not currently record microphone audio. `WaveformVisualizer.jsx` is present as a standalone stream-based component but is not wired into the current `App` upload flow.

| File | Purpose |
|---|---|
| `frontend/package.json` | Defines the Vite `dev`, `build`, and `preview` scripts and React/Vite dependencies. |
| `frontend/package-lock.json` | Locks the npm dependency tree. |
| `frontend/index.html` | Provides the root element and loads `src/main.jsx`. |
| `frontend/src/main.jsx` | Creates the React root, renders `App`, and imports the application stylesheet. |
| `frontend/src/App.jsx` | Coordinates the selected audio file, analysis status, API call, error display, and results view. |
| `frontend/src/services/api.js` | Defines `predictCognitiveLoad`, submits the selected file to `POST ${VITE_API_URL}/predict`, and surfaces API errors. `VITE_API_URL` defaults to `http://localhost:8000`. |
| `frontend/src/components/AudioRecorder.jsx` | Despite its component name, currently provides an audio-file picker and local playback preview; it does not access the microphone. |
| `frontend/src/components/AnalysisResults.jsx` | Displays the predicted class, confidence/probabilities, and canvas/heatmap visualizations for waveform and RMS, \(F_0\), Mel spectrum, and MFCCs. |
| `frontend/src/components/WaveformVisualizer.jsx` | Standalone canvas visualization for a supplied media stream. It is not imported by the current upload-based app flow. |
| `frontend/src/styles.css` | Application layout, component styling, charts, and responsive presentation. |

## Machine Learning Pipeline and Baseline Results

### Feature and label construction

For the saved RAVDESS dataset, the classifier input is a numeric matrix, with one row per recording and the 88 eGeMAPSv02 `Functionals` columns. The target vector \(y\) is the `cognitive_load` column, while `pid` records the actor/participant ID and is used only for grouping—not as a model feature.

`parse_ravdess_filename` maps RAVDESS emotion codes as follows:

| RAVDESS emotion | Target label |
|---|---|
| Neutral (1), calm (2) | `low` |
| Happy (3), sad (4) | `medium` |
| Angry (5), fearful (6), disgusted (7), surprised (8) | `high` |

This is an experimental proxy mapping from acted emotional expression. RAVDESS contains no direct cognitive-load or stress measurements, so these labels must not be read as ground truth for either construct.

The local audio audit found 2,880 WAV paths: 1,440 filenames each appeared twice, once in the top-level actor folders and once under a nested `audio_speech_actors_01-24/` copy. All duplicate paths for the same filename had identical file bytes. All 2,880 files were RAVDESS audio speech (`03-01`); no song recordings or other valid modalities were included. One pair of different repetition filenames also has identical audio bytes, so both filename-distinct recordings are retained in the 1,440-row dataset.

### Evaluation design

The baseline uses `GroupKFold` with `n_splits = min(5, number of unique participants)`. For the current dataset this means five folds, with recordings from a participant kept together rather than split across train and test. In each fold, the pipeline fits a median `SimpleImputer`, followed by a `StandardScaler`, and then the classifier; preprocessing is learned only from that fold's training data.

The three classifiers in `build_models` are:

| Model | Configuration |
|---|---|
| Logistic Regression | `max_iter=2000`, `random_state=42` |
| SVM | RBF kernel, `C=1.0`, probability estimates enabled, `random_state=42` |
| Random Forest | 300 trees, `class_weight="balanced"`, `n_jobs=-1`, `random_state=42` |

Each model is evaluated with grouped out-of-fold predictions. The reported metrics are **Accuracy**, **Macro Precision**, **Macro Recall**, and **Macro F1**. Macro-averaged metrics calculate each class's score and average across classes, giving each class equal weight.

### Experiment modes and saved results

- **Binary (`low` vs. `high`):** samples labeled `medium` are deliberately excluded. The saved binary confusion matrices cover 1,056 recordings (288 `low`, 768 `high`).
- **Three-class (`low`, `medium`, `high`):** all 1,440 current dataset rows are included. This is the mode selected in the checked-in training script, and the saved model artifact is three-class.

The table below reports the metrics corresponding to the checked-in grouped out-of-fold confusion matrices. Values are rounded to three decimal places.

| Task | Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---:|---:|---:|---:|
| Binary | Logistic Regression | 0.894 | 0.864 | 0.871 | 0.867 |
| Binary | SVM | 0.894 | 0.872 | 0.857 | 0.864 |
| Binary | Random Forest | 0.897 | 0.881 | 0.852 | 0.865 |
| Three-class | Logistic Regression | 0.673 | 0.633 | 0.630 | 0.631 |
| Three-class | SVM | 0.679 | 0.630 | 0.620 | 0.618 |
| Three-class | Random Forest | 0.667 | 0.610 | 0.600 | 0.584 |

The current three-class model artifact is Logistic Regression: it has the highest three-class macro F1 among these evaluations. Changing `TASK_TYPE` in `03_cognitive_load_baseline.py` and rerunning the script changes the experiment and replaces the same model output file.

## Visualizations and Confusion Matrices

Each confusion matrix uses **true labels as rows** and **predicted labels as columns**. Counts on the main diagonal are correct predictions; off-diagonal counts are errors. These are grouped out-of-fold predictions, not in-sample training scores.

### Binary: `low` vs. `high`

All three binary matrices show more correct predictions for `high` than `low`, consistent with the larger number of `high` samples. Logistic Regression makes 52 `low`-to-`high` and 60 `high`-to-`low` mistakes. SVM makes 65 and 47 such mistakes, respectively; Random Forest makes 71 and 38.

**Logistic Regression** — 236 `low` and 708 `high` samples correctly classified.

![Binary Logistic Regression grouped out-of-fold confusion matrix](binary/Logistic%20Regression_binary_confusion_matrix.png)

**SVM** — 223 `low` and 721 `high` samples correctly classified.

![Binary SVM grouped out-of-fold confusion matrix](binary/SVM_binary_confusion_matrix.png)

**Random Forest** — 217 `low` and 730 `high` samples correctly classified.

![Binary Random Forest grouped out-of-fold confusion matrix](binary/Random%20Forest_binary_confusion_matrix.png)

### Three-class: `low`, `medium`, and `high`

Across all three matrices, `high` has the largest number of correct predictions and `medium` is the most difficult class. The dominant three-class error is `medium` being predicted as `high` (162, 190, and 248 recordings for Logistic Regression, SVM, and Random Forest respectively). Some `low` samples are also assigned to `medium`, while `low`-to-`high` errors are comparatively fewer.

**Logistic Regression** — the most common error is `medium` → `high` (162).

![Three-class Logistic Regression grouped out-of-fold confusion matrix](three_class/Logistic%20Regression_three_class_confusion_matrix.png)

**SVM** — the most common error is `medium` → `high` (190).

![Three-class SVM grouped out-of-fold confusion matrix](three_class/SVM_three_class_confusion_matrix.png)

**Random Forest** — the most common error is `medium` → `high` (248), with 74 `medium` samples correctly classified.

![Three-class Random Forest grouped out-of-fold confusion matrix](three_class/Random%20Forest_three_class_confusion_matrix.png)

## Setup and Running Instructions

Commands below use **PowerShell on Windows** and assume the shell starts in the repository root.

### 1. Create a Python environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt pandas tqdm jupyter
```

The project has no separate root Python requirements file. `pandas` and `tqdm` are used by the root data scripts, and Jupyter is needed to run the notebook. If PowerShell blocks activation, use the Python executable directly as `.venv\Scripts\python.exe` in the commands below.

### 2. Explore speech or extract features

Open the notebook:

```powershell
jupyter notebook 01_speech_processing.ipynb
```

It defaults to librosa's built-in `libri1` example; set `AUDIO_FILE_PATH` to `test_wav/libri1.wav` in the notebook to use the included WAV file instead.

To generate the one-sample eGeMAPS baseline CSV:

```powershell
python 02_egemaps_extraction.py
```

To rebuild the RAVDESS feature dataset:

```powershell
python prepare_ravdess_features.py
```

The script scans `dataset_ravdess/` next to itself, independent of the current working directory. Place the raw RAVDESS actor folders there before running it; the raw folder is ignored by Git. It accepts only valid audio-speech RAVDESS filenames and processes each recording filename once, even if duplicate folder copies are present.

### 3. Train and evaluate the baseline

The current script setting runs the three-class task:

```powershell
python 03_cognitive_load_baseline.py
```

It reads `voicecare_egemaps_dataset.csv`, prints the grouped out-of-fold metrics, updates the task's confusion-matrix PNGs, and writes the best full-data pipeline to `cognitive_load_model.pkl`. To run the binary task instead, change `TASK_TYPE` from `"three_class"` to `"binary"` in the script and rerun it; `medium` rows are excluded in binary mode. The script requires at least two participant IDs and both required target classes in the selected task.

### Optional: generate a grounded assistant report

The assistant is offline by default when no provider key is configured. Inspect
the feature payload and exact prompts without making an API call:

```powershell
python 04_llm_assistant.py --audio test_wav\libri1.wav --dry-run
python 04_llm_assistant.py --csv voicecare_egemaps_dataset.csv --row-index 0
```

For hosted reports, set `OPENAI_API_KEY` and pass `--provider openai`, or set
`GEMINI_API_KEY` (or `GOOGLE_API_KEY`) and pass `--provider gemini`. The SDKs
are optional and must be installed separately (`openai` or `google-genai`).
Compare decoding settings and save reports to JSON or Markdown with
`--experiment --experiment-output decoding_experiment.md`.

The report is strictly a research/prototype estimate: the current model uses
RAVDESS acted-emotion labels as proxy classes, is not validated on BESST, and
does not provide a clinical diagnosis. Once appropriately governed and
clinically validated examples are available, `build_sft_training_example` and
`export_sft_dataset` can prepare reviewed chat-format SFT data. SFT or LoRA can
align style and terminology but does not establish clinical validity.

To optionally call the helper from an existing backend endpoint, where
`features` is the aligned one-row eGeMAPSv02 DataFrame and `model` is the
loaded pipeline:

```python
from importlib import import_module

assistant = import_module("04_llm_assistant")
sensory_payload = assistant.build_sensory_input(features, model)
summary = assistant.generate_assistant_summary(
    sensory_payload,
    config=assistant.AgentConfig(provider="mock"),
)
```

Select an API provider in `AgentConfig` and configure its key only when the
backend is intentionally allowed to make external requests.

### 4. Start the API

In a terminal from the repository root, with the Python environment activated:

```powershell
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

The API loads the model and initializes OpenSMILE when `backend.main` is imported. Check `http://127.0.0.1:8000/health` for service status and `http://127.0.0.1:8000/docs` for the FastAPI-generated endpoint interface. If the model or runtime dependencies are unavailable, `/health` reports `degraded` and prediction is unavailable until initialization succeeds.

### 5. Start the React frontend

In a second terminal:

```powershell
cd frontend
npm install
```

The API base URL can be configured in `frontend/.env.local`:

```dotenv
VITE_API_URL=http://127.0.0.1:8000
```

`VITE_API_URL` is optional; the frontend defaults to `http://localhost:8000`. It should be a base URL without a trailing slash. Start Vite with:

```powershell
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`, choose an audio file, and select **Analyse recording**. To create a production frontend bundle instead, run `npm run build` from `frontend/`.

### Optional: launch both development services

After Python and npm dependencies are installed, the repository launcher can start the backend and frontend together:

```powershell
python run.py
```

If the model artifact is absent, `run.py` first invokes the training script, which in turn needs `voicecare_egemaps_dataset.csv`. The launcher uses the fixed local URLs and ports documented above and stops the processes it started when you press Ctrl+C.
