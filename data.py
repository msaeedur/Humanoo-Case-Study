from faker import Faker
import numpy as np
import pandas as pd
import random
import os
import json
from datetime import datetime, timedelta

fake = Faker()
random.seed(99)
np.random.seed(99)

N_USERS = 50
N_VIDEOS = 100
INTERACTIONS_PER_USER = 20
AGE_CUTOFF = 1997
SHIFT_FACTOR = 0.3

def gen_users(n):
    users = []
    for _ in range(n):
        dob = fake.date_of_birth(minimum_age=16, maximum_age=60)
        age = datetime.now().year - dob.year
        gender = random.choice(['male','female','diverse'])
        users.append({'user_id': fake.uuid4(), 'age': age, 'gender': gender, 'dob': dob.isoformat()})
    return pd.DataFrame(users)

def gen_videos(n):
    cats = ['Exercise','Mindfullness','Nutrition','Lifestyle']
    videos = []
    for _ in range(n):
        videos.append({
            'video_id': fake.uuid4(),
            'category': random.choice(cats),
            'duration_sec': int(np.random.gamma(shape=2, scale=30))
        })
    return pd.DataFrame(videos)

def attention_frac(age, shift=False):
    base = np.clip(np.random.beta(a=2+age/50, b=2), 0.05, 0.95)
    if shift and age <= (datetime.now().year - AGE_CUTOFF):
        base *= (1 - SHIFT_FACTOR)
    return base

def gen_interactions(users, videos, shift=False):
    rows = []
    for _, u in users.iterrows():
        for _ in range(INTERACTIONS_PER_USER):
            v = videos.sample(1).iloc[0]
            frac = attention_frac(u.age, shift=shift)
            watched = int(v.duration_sec * frac)
            rows.append({
                'user_id': u.user_id,
                'video_id': v.video_id,
                'watched_sec': watched,
                'total_sec': v.duration_sec,
                'fraction': frac,
                'timestamp': (datetime.now() - timedelta(days=random.randint(0,30))).isoformat()
            })
    return pd.DataFrame(rows)

def build_dataset():
    os.makedirs("data", exist_ok=True)
    users = gen_users(N_USERS)
    videos = gen_videos(N_VIDEOS)
    hist = gen_interactions(users, videos, shift=False)
    new = gen_interactions(users, videos, shift=True)
    users.to_csv("data/users.csv", index=False)
    videos.to_csv("data/videos.csv", index=False)
    hist.to_csv("data/historical_interactions.csv", index=False)
    new.to_csv("data/new_interactions.csv", index=False)
    with open("data/meta.json","w") as f:
        json.dump({"AGE_CUTOFF":AGE_CUTOFF,"SHIFT_FACTOR":SHIFT_FACTOR},f)

if __name__ == "__main__":
    build_dataset()