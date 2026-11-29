#python -m pip install librosa numpy pandas scikit-learn matplotlib
import sys
import os
import librosa
import numpy as np


def erosseg(bpm, ac, sr):
    lag = int(round(60 * sr / (512 * bpm)))
    return ac[lag] / ac[0] if 0 < lag < len(ac) else 0


def analyze(music):
  y, sr = librosa.load(music, sr=22050, mono=True, offset=30, duration=60)
  rms = librosa.feature.rms(y=y)
  tempo, beats = librosa.beat.beat_track(y=y, sr=sr, start_bpm = 120)
  tempo = float(np.atleast_1d(tempo)[0])
  beat_time = librosa.frames_to_time(beats, sr=sr)
  centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
  zcr = librosa.feature.zero_crossing_rate(y)
  mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
  chroma = librosa.feature.chroma_stft(y=y, sr=sr)
  onset = librosa.onset.onset_strength(y=y, sr=sr)
  ac = librosa.autocorrelate(onset)
  dupla_arany = erosseg(tempo * 2, ac, sr) / erosseg(tempo, ac, sr)
  #fel_arany   = erosseg(tempo / 2, ac, sr) / erosseg(tempo, ac, sr)
  return np.concatenate([
        [tempo, dupla_arany],
        [rms.mean(), rms.std()],
        [centroid.mean(), zcr.mean()],
        mfcc.mean(axis=1),     # 20 szám
        mfcc.std(axis=1),      # 20 szám
        chroma.mean(axis=1),   # 12 szám
        beat_time,
    ])