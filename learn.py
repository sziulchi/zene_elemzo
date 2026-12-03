import os
import pandas as pd
import librosa
from analyze import analyze

sorok = []
for mufaj in os.listdir("data"):
    mappa = os.path.join("data", mufaj)
    for fajl in os.listdir(mappa):
        utvonal = os.path.join(mappa, fajl)
        hossz = librosa.get_duration(path=utvonal)
        for resz, arany in enumerate([0.2, 0.5, 0.75]):
            kezdet = hossz * arany
            y, sr = librosa.load(utvonal, sr=22050, mono=True, offset=kezdet, duration=30)
            v = analyze(y, sr)
            sorok.append([fajl, mufaj, resz] + list(v))
            print(mufaj, fajl, resz)

       
nevek = (["fajl", "mufaj", "resz", "tempo", "dupla_arany", "rms_atlag", "rms_szoras",
          "fenyesseg", "zajossag"]
         + [f"mfcc{i}_atlag" for i in range(20)]
         + [f"mfcc{i}_szoras" for i in range(20)]
         + [f"chroma{i}" for i in range(12)])

df = pd.DataFrame(sorok, columns=nevek)
df.to_csv("adatbazis.csv", index=False)
print(df.shape)



print(df.groupby("mufaj")[["tempo", "dupla_arany", "rms_atlag", "fenyesseg"]].mean())
