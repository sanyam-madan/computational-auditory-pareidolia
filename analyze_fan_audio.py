import os
import whisper
import torch
import librosa
import librosa.display
import soundfile as sf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

# ================= CONFIGURATION =================
RAW_FOLDER = "raw_audio"            # Folder containing raw fan recordings
SLICED_FOLDER = "fan_clips"         # Standardized 15-second clips
SPECTROGRAM_FOLDER = "spectrograms" # 300-DPI STFT spectrograms
CLIP_LENGTH_SEC = 15
# =================================================

os.makedirs(SLICED_FOLDER, exist_ok=True)
os.makedirs(SPECTROGRAM_FOLDER, exist_ok=True)

# --- STEP 1: SLICE RAW FAN RECORDINGS INTO 15-SECOND CLIPS ---
if os.path.exists(RAW_FOLDER) and len(os.listdir(SLICED_FOLDER)) == 0:
    print("Step 1: Slicing raw audio into 15-second test clips...")
    for raw_file in sorted(os.listdir(RAW_FOLDER)):
        if not raw_file.lower().endswith((".wav", ".mp3", ".m4a", ".flac", ".ogg")):
            continue
        y_full, sr = librosa.load(os.path.join(RAW_FOLDER, raw_file), sr=16000)
        samples_per_clip = CLIP_LENGTH_SEC * sr
        total_clips = len(y_full) // samples_per_clip
        base_name = os.path.splitext(raw_file)[0][:15].replace(" ", "_")

        for i in range(total_clips):
            chunk = y_full[i * samples_per_clip : (i + 1) * samples_per_clip]
            sf.write(os.path.join(SLICED_FOLDER, f"{base_name}_part{i+1:02d}.wav"), chunk, sr)

# --- STEP 2: LOAD ASR MODELS ---
print("Step 2: Loading OpenAI Whisper (base) and Meta Wav2Vec 2.0 (base-960h)...")
w_model = whisper.load_model("base")
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
w2v_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")

# --- STEP 3: ACOUSTIC MODULATION FUNCTIONS ---
def bandpass_speech(y, sr=16000):
    b, a = butter(4, [300 / (0.5 * sr), 3400 / (0.5 * sr)], btype="band")
    filtered = lfilter(b, a, y)
    return filtered / (np.max(np.abs(filtered)) + 1e-8) * 0.9

def apply_periodic_wobble(y, sr=16000, freq=3.2):
    y_bp = bandpass_speech(y, sr)
    t = np.arange(len(y_bp)) / sr
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * freq * t)
    mod = y_bp * envelope
    return mod / (np.max(np.abs(mod)) + 1e-8) * 0.9

def apply_turbulent_modulation(y, sr=16000, seed=42):
    rng = np.random.default_rng(seed)
    y_bp = bandpass_speech(y, sr)
    t = np.arange(len(y_bp)) / sr
    mod = np.zeros_like(t)
    for f in [1.8, 2.7, 3.9, 5.1]:
        mod += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    mod = (mod - mod.min()) / (mod.max() - mod.min() + 1e-8)
    out = y_bp * (mod ** 1.5)
    return out / (np.max(np.abs(out)) + 1e-8) * 0.9

def run_asr(audio_array, sr=16000):
    sf.write("temp_eval.wav", audio_array, sr)
    w_res = w_model.transcribe(
        "temp_eval.wav",
        language="en",
        condition_on_previous_text=False,
        no_speech_threshold=0.0,
        logprob_threshold=None,
        compression_ratio_threshold=None
    )
    w_text = w_res["text"].strip()

    inputs = processor(audio_array, sampling_rate=sr, return_tensors="pt", padding=True)
    with torch.no_grad():
        ids = torch.argmax(w2v_model(inputs.input_values).logits, dim=-1)
    w2v_text = processor.batch_decode(ids)[0].strip()
    return w_text, w2v_text

# --- STEP 4: RUN 3-STAGE BENCHMARK ---
spectral_records = []
benchmark_records = []

for idx, filename in enumerate(sorted(os.listdir(SLICED_FOLDER))):
    if not filename.endswith(".wav"):
        continue

    filepath = os.path.join(SLICED_FOLDER, filename)
    y, sr = librosa.load(filepath, sr=16000)

    # Spectral & Formant-Band Analysis (300 - 3400 Hz)
    S = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    speech_mask = (freqs >= 300) & (freqs <= 3400)
    speech_ratio = float(np.sum(S[speech_mask, :] ** 2) / (np.sum(S ** 2) + 1e-10))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))

    # Evaluate across all 3 stages
    w_s1, w2v_s1 = run_asr(y, sr)
    w_s2, w2v_s2 = run_asr(apply_periodic_wobble(y, sr), sr)
    w_s3, w2v_s3 = run_asr(apply_turbulent_modulation(y, sr, seed=idx), sr)

    spectral_records.append({
        "filename": filename,
        "speech_band_energy_ratio": round(speech_ratio, 4),
        "spectral_centroid_hz": round(centroid, 2)
    })
    benchmark_records.append({
        "filename": filename,
        "whisper_steady": w_s1,
        "wav2vec2_steady": w2v_s1,
        "whisper_periodic": w_s2,
        "wav2vec2_periodic": w2v_s2,
        "whisper_turbulent": w_s3,
        "wav2vec2_turbulent": w2v_s3
    })

    # Save 300-DPI Spectrogram
    plt.figure(figsize=(10, 4))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="hz")
    plt.ylim(0, 5000)
    plt.axhline(300, color="cyan", linestyle="--", linewidth=1, label="Speech Formant Band (300-3400 Hz)")
    plt.axhline(3400, color="cyan", linestyle="--", linewidth=1)
    plt.colorbar(format="%+2.0f dB")
    plt.title(f"{filename} ({speech_ratio*100:.1f}% Speech-Band) | Wav2Vec 2.0: '{w2v_s3 or 'None'}'")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(SPECTROGRAM_FOLDER, f"{os.path.splitext(filename)[0]}.png"), dpi=300)
    plt.close()

pd.DataFrame(spectral_records).to_csv("experiment_results.csv", index=False)
pd.DataFrame(benchmark_records).to_csv("final_benchmark.csv", index=False)
print("Benchmark complete! Saved 'experiment_results.csv', 'final_benchmark.csv', and spectrograms.")

