#python -m pip install librosa numpy pandas scikit-learn matplotlib
import sys
import os
import librosa
import numpy as np
import pandas pd
import analyze

print(analyze("sample4.mp3")[1], analyze("sample7.mp3")[1])

sorok = []
for mufaj in os.listdir("data"):
    mappa = os.path.join("data", mufaj)
    for fajl in os.listdir(mappa):
        utvonal = os.path.join(mappa, fajl)
        print(mufaj, fajl)
        v = analyze(utvonal)
        sorok.append([fajl, mufaj] + list(v))

nevek = (["fajl", "mufaj", "tempo", "dupla_arany", "rms_atlag", "rms_szoras",
          "fenyesseg", "zajossag"]
         + [f"mfcc{i}_atlag" for i in range(20)]
         + [f"mfcc{i}_szoras" for i in range(20)]
         + [f"chroma{i}" for i in range(12)])

df = pd.DataFrame(sorok, columns=nevek)
df.to_csv("adatbazis.csv", index=False)
print(df.shape)



df.groupby("mufaj")[["tempo", "dupla_arany", "rms_atlag", "fenyesseg"]].mean()
