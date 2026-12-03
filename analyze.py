import librosa
import numpy as np

def erosseg(bpm, ac, sr):
    lag = int(round(60 * sr / (512 * bpm)))
    return ac[lag] / ac[0] if 0 < lag < len(ac) else 0

def analyze(y, sr):
  rms = librosa.feature.rms(y=y)
  tempo, beats = librosa.beat.beat_track(y=y, sr=sr, start_bpm = 120)
  tempo = float(np.atleast_1d(tempo)[0])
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
        mfcc.mean(axis=1),     
        mfcc.std(axis=1),     
        chroma.mean(axis=1), 
    ])

