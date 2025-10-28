import pandas as pd
import pickle
import os
from sklearn.preprocessing import LabelEncoder
import cornac
from cornac.models import MF

INTERACTION_FILE = "data/historical_interactions.csv"
MODEL_FILE = "model/mf.pkl"
ENCODER_FILE = "model/encoders.pkl"

def load_data():
    df = pd.read_csv(INTERACTION_FILE)
    return df[df.fraction>0]

def build_cornac_train(df):
    le_u = LabelEncoder()
    le_v = LabelEncoder()
    uids = le_u.fit_transform(df.user_id)
    vids = le_v.fit_transform(df.video_id)
    ratings = df.fraction.values
    return cornac.data.Dataset.from_uir(zip(uids, vids, ratings)), le_u, le_v

def train_model():
    df = load_data()
    data, le_u, le_v = build_cornac_train(df)
    mf = MF(k=10, max_iter=20, learning_rate=0.01, lambda_reg=0.01, seed=42)
    mf.fit(data)
    os.makedirs("model", exist_ok=True)
    with open(MODEL_FILE,"wb") as f:
        pickle.dump(mf, f)
    with open(ENCODER_FILE,"wb") as f:
        pickle.dump({"user":le_u,"video":le_v}, f)
    print("model saved")

if __name__ == "__main__":
    train_model()