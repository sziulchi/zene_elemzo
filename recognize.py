import numpy as np
import pandas as pd
import librosa
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from analyze import analyze


KUSZOB = 90

ARANYOK = [0.2, 0.5, 0.75]   
df = pd.read_csv("adatbazis.csv")
X = df.drop(columns=["fajl", "mufaj", "resz"])
y = df["mufaj"]
modell = RandomForestClassifier(n_estimators=300, random_state=0)
modell.fit(X, y)

skala = StandardScaler().fit(X)

def normal(v):
    z = skala.transform(v)
    return z / np.linalg.norm(z, axis=1, keepdims=True)

adatbazis_vekt = normal(X)


def jellemzok(fajl):
    hossz = librosa.get_duration(path=fajl)
    vektorok = []
    for arany in ARANYOK:
        y_, sr = librosa.load(fajl, sr=22050, mono=True, offset=hossz * arany, duration=30)
        vektorok.append(analyze(y_, sr))
    return pd.DataFrame(vektorok, columns=X.columns)


def mufaj_tipp(X_uj):
    valsz = modell.predict_proba(X_uj).mean(axis=0)
    sorrend = np.argsort(valsz)[::-1]
    for i in sorrend:
        print(f"  {modell.classes_[i]:<10} {valsz[i]:.0%}")
    return modell.classes_[sorrend[0]]


def leghasonlobb(X_uj, mufaj):
    uj = normal(X_uj)                      
    maszk = (df["mufaj"] == mufaj).values
    eredmeny = []
    for fajl in df.loc[maszk, "fajl"].unique():
        sorok = (df["fajl"] == fajl).values
        S = uj @ adatbazis_vekt[sorok].T    
        pont = S.max(axis=1).mean()
        eredmeny.append((fajl, max(0.0, pont) * 100))
    eredmeny.sort(key=lambda e: e[1], reverse=True)
    return eredmeny


def felismer(fajl, kuszob=KUSZOB):
    X_uj = jellemzok(fajl)

    print("Műfaj valószínűségek:")
    mufaj = mufaj_tipp(X_uj)
    print("Műfaj:", mufaj)

    lista = leghasonlobb(X_uj, mufaj)
    nev, hasonlosag = lista[0]
    cim = nev.rsplit(".", 1)[0]

    if hasonlosag >= kuszob:
        print(f"\nFelismertem a zenét: {cim}  ({hasonlosag:.0f}% egyezés)")
        return {"mufaj": mufaj, "felismert": True, "zene": cim, "hasonlosag": hasonlosag}

    print(f"\nNem ismertem fel biztosan (legjobb egyezés {hasonlosag:.0f}% < {kuszob}%).")
    print(f"Ajánlott zene: {cim}  ({hasonlosag:.0f}% hasonló)")
    if len(lista) > 1:
        print("További hasonló számok:")
        for n, h in lista[1:3]:
            print(f"  {n.rsplit('.', 1)[0]}  ({h:.0f}%)")
    return {"mufaj": mufaj, "felismert": False, "zene": cim, "hasonlosag": hasonlosag}


