# ShrutiSense

### A Hybrid Carnatic Music Intelligence and Audio Processing Platform

ShrutiSense is a research-oriented music intelligence platform designed for Carnatic musicians, students, educators and researchers.

The platform combines digital signal processing, machine learning, deep learning-based source separation and music-theoretic knowledge to analyze and manipulate musical recordings.

## Core Features

- Fundamental frequency and pitch contour extraction using pYIN.
- Automatic tonic candidate estimation with user confirmation.
- Tonic-relative swara identification.
- Raga classification using multi-resolution melodic representations.
- Knowledge-based raga scale compatibility analysis.
- Melodic movement and gamaka-related feature extraction.
- Guided scale practice using sequence alignment.
- Vocal and accompaniment separation using HTDemucs.
- Independent pitch and tempo transformation.
- Non-destructive stem mixing and audio export.

## Research Results

The raga classification experiments use 480 Carnatic recordings representing 40 ragas and 64 artists.

Artist-independent, four-fold cross-validation produced the following pooled classification accuracies:

| Feature representation                 | Random Forest accuracy |
| -------------------------------------- | ---------------------: |
| Pitch-class histogram                  |                 78.54% |
| Histogram and melodic transitions      |                 82.08% |
| Multi-resolution melodic phrase fusion |                 85.83% |

The final multi-resolution model achieved a macro F1-score of 0.8523.

Automatic tonic estimation achieved 83.13% top-1 and 98.54% top-3 candidate accuracy within a 50-cent octave-independent tolerance on the evaluated dataset.

These results represent dataset-specific research benchmarks and do not guarantee equivalent performance on short or previously unseen recording conditions.

## Technology Stack

- Python
- NumPy, SciPy and Librosa
- Scikit-learn
- PyTorch and Demucs
- FFmpeg and SoundFile
- FastAPI and Pydantic
- SQLAlchemy and SQLite
- React and TypeScript (planned frontend)

## Repository Structure

- `audio-service/`: Audio processing, machine learning and backend services.
- `frontend/`: User-facing web application.
- `research/`: Training experiments, evaluation and research notebooks.
- `datasets/`: Dataset acquisition and preprocessing resources.
- `models/`: Trained model documentation and local artifacts.
- `docs/`: Technical documentation and research manuscript.

## Development Status

Core musical intelligence, source separation, audio transformation, processing orchestration and database persistence have been implemented and evaluated.

REST API development, frontend integration and deployment are currently in progress.

## Research and Reproducibility

Raw datasets, trained model binaries, private recordings and generated audio files are excluded from version control.

Dataset acquisition instructions, feature extraction pipelines, experimental configurations and evaluation procedures will be documented to support reproducibility.

## License

Project licensing is pending. Third-party datasets, models and libraries remain subject to their respective licenses.
