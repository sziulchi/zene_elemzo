#python -m pip install librosa numpy pandas scikit-learn matplotlib - lokális futtatáshoz szükséges csomagok
from recognize import felismer
from analyze import analyze
import librosa


y, sr = librosa.load("test/test1.mp3", sr=22050, mono=True)
print(analyze(y, sr))

print(felismer("test/test1.mp3"))