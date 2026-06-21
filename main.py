from fastapi import FastAPI, UploadFile, File
import librosa
import numpy as np
import tempfile
import os

app = FastAPI()


def analyze_audio(audio_path: str):
    y, sr = librosa.load(audio_path, sr=16000)

    duration = librosa.get_duration(y=y, sr=sr)

    # RMS Energy
    rms = librosa.feature.rms(y=y)[0]

    avg_volume = float(np.mean(rms))
    volume_std = float(np.std(rms))

    # Pitch using YIN
    pitches = librosa.yin(
        y,
        fmin=80,
        fmax=400,
        sr=sr
    )

    pitches = pitches[np.isfinite(pitches)]

    if len(pitches) > 0:
        avg_pitch = float(np.mean(pitches))
        pitch_std = float(np.std(pitches))
    else:
        avg_pitch = 0
        pitch_std = 0

    # Pause Detection
    intervals = librosa.effects.split(
        y,
        top_db=25
    )

    speech_duration = 0

    for start, end in intervals:
        speech_duration += (end - start) / sr

    pause_duration = duration - speech_duration

    pause_ratio = (
        pause_duration / duration
        if duration > 0
        else 0
    )

    # Modulation Score
    pitch_score = min(pitch_std / 30.0, 1.0)

    volume_score = min(volume_std / 0.1, 1.0)

    modulation_score = (
        pitch_score * 50 +
        volume_score * 50
    )

    return {
        "duration_seconds": round(duration, 2),

        "avg_pitch_hz": round(avg_pitch, 2),

        "pitch_variation": round(pitch_std, 2),

        "avg_volume": round(avg_volume, 4),

        "volume_variation": round(volume_std, 4),

        "speech_duration": round(
            speech_duration,
            2
        ),

        "pause_duration": round(
            pause_duration,
            2
        ),

        "pause_ratio": round(
            pause_ratio,
            2
        ),

        "modulation_score": round(
            modulation_score,
            2
        )
    }


@app.post("/analyze")
async def analyze_audio_endpoint(
        file: UploadFile = File(...)
):

    suffix = os.path.splitext(
        file.filename
    )[1]

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    ) as temp_file:

        temp_file.write(
            await file.read()
        )

        temp_path = temp_file.name

    try:
        result = analyze_audio(temp_path)
        return result

    finally:
        os.remove(temp_path)