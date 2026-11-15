#python -m pip install librosa numpy pandas scikit-learn matplotlib
import sys

import librosa
import numpy as np

y, sr = librosa.load("musics/On_and_on.wav", sr=22050, mono=True, offset=0, duration=30)
print(y, sr)

#python main.py musics/On_and_on.wav