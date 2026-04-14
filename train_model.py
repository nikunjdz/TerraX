"""
TerraX — ML Model Trainer
Run once after placing Crop_recommendation.csv in this folder.
Download CSV from: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
"""
import os, pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

CSV   = "Crop_recommendation.csv"
MODEL = "crop_model.pkl"

if not os.path.exists(CSV):
    print(f"❌  {CSV} not found.\n    Download from Kaggle first.")
else:
    df = pd.read_csv(CSV)
    X  = df[["N","P","K","temperature","humidity","ph","rainfall"]].values
    y  = df["label"].values
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(Xtr, ytr)
    acc = accuracy_score(yte, clf.predict(Xte))
    print(f"✅  Accuracy: {acc*100:.2f}%")
    pickle.dump(clf, open(MODEL,"wb"))
    print(f"💾  Saved: {MODEL}")