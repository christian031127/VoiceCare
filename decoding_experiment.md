# VoiceCare Decoding Experiment
## Setting 1
- Provider: gemini
- Model: gemini-2.5-flash
- Temperature: 0.0
- Top-p: 1.0

1. Executive Assessment
Based on the supplied sensory payload for patient ID (pid) 1, the VoiceCare model prediction classifies the current acoustic sample as "low" with a probability of 0.5835 (58.35%), while the probability for the "high" class is 0.4165 (41.65%). A total of 88 acoustic features were analyzed. This output represents a research estimate derived from proxy labels and does not constitute a measured clinical state or medical diagnosis.

2. Key Acoustic and Model Indicators
The analysis incorporates 88 feature descriptors, including specific values across fundamental frequency, harmonics-to-noise, jitter, shimmer, loudness/energy, spectral alpha ratio, and spectral slope:
- **Fundamental Frequency (Semitones):** F0semitoneFrom27.5Hz_sma3nz_amean is 24.263884, percentile 50.0 is 23.90738, and stddevNorm is 0.10417108.
- **Harmonics-to-Noise:** HNRdBACF_sma3nz_amean is 2.2673113, with a stddevNorm of 1.2860848.
- **Jitter:** jitterLocal_sma3nz_amean is 0.037904795, and stddevNorm is 0.9456391.
- **Loudness and Energy:** equivalentSoundLevel_dBp is -47.939644, loudnessPeaksPerSec is 2.1276596, loudness_sma3_amean is 0.110050865, percentile 50.0 is 0.011108265, and stddevNorm is 1.41079.
- **Shimmer:** shimmerLocaldB_sma3nz_amean is 1.4894191, with a stddevNorm of 0.72059.
- **Spectral Alpha Ratio:** alphaRatioUV_sma3nz_amean is -2.23288, alphaRatioV_sma3nz_amean is -11.643292, and alphaRatioV_sma3nz_stddevNorm is -0.5451915.
- **Spectral Slope:** slopeUV0-500_sma3nz_amean is 0.05806425, slopeUV500-1500_sma3nz_amean is 0.011219681, slopeV0-500_sma3nz_amean is 0.07354607, and slopeV500-1500_sma3nz_amean is -0.010039252.
- Additional context or physiological findings not listed above were not supplied in the sensory payload.

3. Confidence, Limitations & Caveats
Model probabilities are classifier

## Setting 2
- Provider: gemini
- Model: gemini-2.5-flash
- Temperature: 0.2
- Top-p: 0.9

### 1. Executive Assessment
For participant PID 1, the VoiceCare automated research model predicted a class of **low** with a model probability of 0.5835 (58.35%), alongside a **high** class probability of 0.4165 (41.65%). The analysis evaluated 88 acoustic features derived from the supplied sensory payload. This output represents a research estimate derived from proxy labels rather than a measured clinical state or medical diagnosis.

### 2. Key Acoustic and Model Indicators
The evaluated feature set comprises the following key descriptors:
* **Fundamental Frequency (Semitones):** 
  * `F0semitoneFrom27.5Hz_sma3nz_amean`: 24.263884
  * `F0semitoneFrom27.5Hz_sma3nz_percentile50.0`: 23.90738
  * `F0semitoneFrom27.5Hz_sma3nz_stddevNorm`: 0.10417108
* **Harmonics-to-Noise Ratio (HNR):** 
  * `HNRdBACF_sma3nz_amean`: 2.2673113
  * `HNRdBACF_sma3nz_stddevNorm`: 1.2860848
* **Jitter:** 
  * `jitterLocal_sma3nz_amean`: 0.037904795
  * `jitterLocal_sma3nz_stddevNorm`: 0.9456391
* **Loudness and Energy:** 
  * `equivalentSoundLevel_dBp`: -47.939644
  * `loudnessPeaksPerSec`: 2.1276596
  * `loudness_sma3_amean`: 0.110050865
  * `loudness_sma3_percentile50.0`: 0.011108265
  * `loudness_sma3_stddevNorm`: 1.41079
* **Shimmer:** 
  * `shimmerLocaldB_sma3nz_amean`: 1.4894191
  * `shimmerLocaldB_sma3nz_stddevNorm`: 0.72059
* **Spectral Alpha Ratio:** 
  * `alphaRatioUV_sma3nz_amean`: -2.23288
  * `alphaRatioV_sma3nz_amean`: -11.643292
  * `alphaRatioV_sma3nz_stddevNorm`: -0.5451915
* **Spectral Slope:** 
  * `slopeUV0-500_sma3nz_amean`: 0.05806425
  * `slopeUV500-1500_sma3nz_amean`: 0.

## Setting 3
- Provider: gemini
- Model: gemini-2.5-flash
- Temperature: 0.7
- Top-p: 0.95

1. Executive Assessment
For participant ID (pid) 1, the VoiceCare acoustic model generated a prediction of "low" based on 88 evaluated features. The associated class probabilities are 0.5835056983698097 for the "low" class and 0.4164943016301903 for the "high" class. 

2. Key Acoustic and Model Indicators
The analysis incorporated 88 feature descriptors, which include the following key acoustic measurements:
- **Fundamental Frequency (semitones):** F0semitoneFrom27.5Hz_sma3nz_amean (24.263884), F0semitoneFrom27.5Hz_sma3nz_percentile50.0 (23.90738), and F0semitoneFrom27.5Hz_sma3nz_stddevNorm (0.10417108).
- **Harmonics-to-Noise:** HNRdBACF_sma3nz_amean (2.2673113) and HNRdBACF_sma3nz_stddevNorm (1.2860848).
- **Jitter:** jitterLocal_sma3nz_amean (0.037904795) and jitterLocal_sma3nz_stddevNorm (0.9456391).
- **Loudness and Energy:** equivalentSoundLevel_dBp (-47.939644), loudnessPeaksPerSec (2.1276596), loudness_sma3_amean (0.110050865), loudness_sma3_percentile50.0 (0.011108265), and loudness_sma3_stddevNorm (1.41079).
- **Shimmer:** shimmerLocaldB_sma3nz_amean (1.4894191) and shimmerLocaldB_sma3nz_stddevNorm (0.72059).
- **Spectral Alpha Ratio:** alphaRatioUV_sma3nz_amean (-2.23288), alphaRatioV_sma3nz_amean (-11.643292), and alphaRatioV_sma3nz_stddevNorm (-0.5451915).
- **Spectral Slope:** slopeUV0-500_sma3nz_amean (0.05806425), slopeUV500-1500_sma3nz_amean (0.011219681), slopeV0-500_sma3nz_amean (0.07354607), and slopeV500-1500_sma3nz_amean (-0.010039252).
- Any contextual factors, symptoms, physiological findings, or additional measurements not listed above were not supplied.

3. Confidence, Limitations
