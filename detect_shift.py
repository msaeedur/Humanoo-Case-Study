import pandas as pd
import numpy as np
import pickle
import json
from scipy.stats import ks_2samp
from datetime import datetime

MODEL_FILE = "model/mf.pkl"
ENCODER_FILE = "model/encoders.pkl"
NEW_INTERACTIONS = "data/new_interactions.csv"
META_FILE = "data/meta.json"

def load_model():
    with open(MODEL_FILE,"rb") as f:
        model = pickle.load(f)
    with open(ENCODER_FILE,"rb") as f:
        enc = pickle.load(f)
    return model, enc

def predict(model, enc, df):
    le_u = enc["user"]
    le_v = enc["video"]
    df = df[df.user_id.isin(le_u.classes_) & df.video_id.isin(le_v.classes_)]
    preds = []
    for _, row in df.iterrows():
        u = le_u.transform([row.user_id])[0]
        v = le_v.transform([row.video_id])[0]
        preds.append(model.score(u,v))
    df = df.copy()
    df["pred_fraction"] = preds
    return df

def cohort(df):
    with open(META_FILE) as f:
        cutoff = json.load(f)["AGE_CUTOFF"]
    year = pd.to_datetime(df.timestamp).dt.year
    age = year - pd.to_datetime(df.dob).dt.year
    return np.where(age <= (datetime.now().year - cutoff), "GenZ", "PreGenZ")

def analyze():
    model, enc = load_model()
    new = pd.read_csv(NEW_INTERACTIONS)
    users = pd.read_csv("data/users.csv")
    new = new.merge(users, on="user_id")
    new = predict(model, enc, new)
    new["cohort"] = cohort(new)
    preds = new["pred_fraction"].values
    obs = new["fraction"].values
    delta = obs - preds
    new["delta"] = delta
    cohorts = new.groupby("cohort").agg(
        mean_pred=("pred_fraction","mean"),
        mean_obs=("fraction","mean"),
        mean_delta=("delta","mean")
    ).reset_index()
    print(cohorts)
    genz_pred = new[new.cohort=="GenZ"]["pred_fraction"].values
    genz_obs = new[new.cohort=="GenZ"]["fraction"].values
    ks_stat, pval = ks_2samp(genz_pred, genz_obs)
    print(f"K-S test GenZ: stat={ks_stat:.4f}, p={pval:.4f}")
    return {"ks_stat":ks_stat,"p_value":pval}

if __name__ == "__main__":
    res = analyze()
    # print(res)