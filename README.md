# Computational Auditory Pareidolia: Benchmarking ASR Hallucinations in Modulated Mechanical Fan Noise

**[📄 Read Full Research Paper (PDF)](./Computational_Auditory_Pareidolia_Sanyam_Madan(final).pdf)** • **[🐍 Python Pipeline](./analyze_fan_audio.py)** • **[🏛️ Zenodo DOI: 10.5281/zenodo.24873413](https://zenodo.org)** • **[🐍 Python Pipeline](./analyze_fan_audio.py)** • **[📊 Benchmark Dataset (CSV)](./final_benchmark.csv)**


> **Why do rotating fans sometimes sound like they are whispering words—and do AI speech-recognition models hear them too?**  
> This repository contains the reproducible signal-processing pipeline, benchmark datasets, spectrograms, and IEEE-formatted research paper investigating **computational auditory pareidolia** across **OpenAI Whisper** and **Meta Wav2Vec 2.0**.

---

### Key Findings (N = 21 Standardized Clips × 3 Acoustic Regimes)

| Acoustic Condition | OpenAI Whisper (`base`) | Meta Wav2Vec 2.0 (`base-960h`) | Dominant Transcribed Output |
| :--- | :---: | :---: | :--- |
| **Stage 1: Steady Studio Fan** | `0.0%` (0/21) | `0.0%` (0/21) | Empty (`<blank>`) across all clips |
| **Stage 2: Periodic 3.2 Hz Wobble** | `0.0%` (0/21) | **`100.0%` (21/21)** | Sustained open vowel (`/ɑː/` — `'AAA...'`) |
| **Stage 3: Turbulent Modulation** | `0.0%` (0/21) | **`42.9%` (9/21)** | Vowel shifts (`/ɑː/`, `/iː/`) & words (`'A CAL THE'`) |

* **Spectral Energy Alone Is Not Enough:** Even when 91.8% of a fan's acoustic energy sat inside the 300 Hz–3,400 Hz vocal formant band, flat airflow produced **0% hallucinations**.
* **Syllable-Rate Modulation Is the Catalyst:** Introducing periodic (3.2 Hz) or turbulent (1.8–5.1 Hz) amplitude modulation caused pure acoustic-CTC models (Wav2Vec 2.0) to lock onto vocal formants and emit vowels and lexical fragments.
* **Decoder Priors Suppress Illusions:** Sequence-to-sequence models (Whisper) suppressed pseudo-formant modulations across all 63 evaluations even with confidence thresholds disabled.

---

### Results Visualized

![ASR Hallucination Comparison](./figure2_asr_comparison.png)

---

### Repository Structure

```text
├── Computational_Auditory_Pareidolia_Sanyam_Madan-v3.pdf   # Full IEEE-style research paper
├── analyze_fan_audio.py                                    # 3-stage acoustic slicing & ASR benchmark script
├── final_benchmark.csv                                     # Model outputs across all 21 fan clips
├── experiment_results.csv                                  # Speech-band energy ratios & spectral centroids
├── freesound_commu_part01.png                              # 300-DPI STFT spectrogram (300-3400 Hz band)
└── figure2_asr_comparison.png                              # 3-stage hallucination comparison bar chart
```

---

### Quickstart

```bash
pip install openai-whisper transformers torch librosa soundfile numpy pandas scipy matplotlib
python analyze_fan_audio.py
```

---

### Citation

```bibtex
@misc{madan2026pareidolia,
  author       = {Madan, Sanyam},
  title        = {Computational Auditory Pareidolia: Benchmarking Acoustic-CTC vs. Sequence-to-Sequence ASR Hallucinations in Modulated Mechanical Fan Noise},
  year         = {2026},
  institution  = {Dr. Akhilesh Das Gupta Institute of Professional Studies (ADGIPS), GGSIPU}
}
```

