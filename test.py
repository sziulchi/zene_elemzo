import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score, cross_val_predict
from sklearn.metrics import confusion_matrix

df = pd.read_csv("adatbazis.csv")

X = df.drop(columns=["fajl", "mufaj", "resz"])
y = df["mufaj"]
csoport = df["fajl"]

modell = RandomForestClassifier(n_estimators=300, random_state=0)
cv = GroupKFold(n_splits=5)

pontok = cross_val_score(modell, X, y, cv=cv, groups=csoport)
print("Pontosság:", pontok.mean(), pontok)

tipp = cross_val_predict(modell, X, y, cv=cv, groups=csoport)
mufajok = sorted(y.unique())
print(mufajok)
print(confusion_matrix(y, tipp, labels=mufajok))




valsz = cross_val_predict(modell, X, y, cv=cv, groups=csoport, method="predict_proba")
valsz = pd.DataFrame(valsz, columns=sorted(y.unique()))
valsz["fajl"] = df["fajl"].values
valsz["valodi"] = y.values

szamonkent = valsz.groupby("fajl").agg({**{m: "mean" for m in mufajok}, "valodi": "first"})
szamonkent["tipp"] = szamonkent[mufajok].idxmax(axis=1)

print("Számonkénti pontosság:", (szamonkent["tipp"] == szamonkent["valodi"]).mean())
print(confusion_matrix(szamonkent["valodi"], szamonkent["tipp"], labels=mufajok))