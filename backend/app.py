from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import tensorflow as tf
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")
model = tf.keras.models.load_model(
    "models/recommendation_model.keras"
)

@app.get("/recommend/{user_id}")
def recommend(user_id: int):

    user_movies = ratings[
        ratings['userId'] == user_id
    ]['movieId']

    unseen_movies = movies[
        ~movies['movieId'].isin(user_movies)
    ].copy()

    # Create movie indices
    unseen_movies['movie'] = range(len(unseen_movies))

    # Predict ratings
    predictions = model.predict([
        np.array([user_id] * len(unseen_movies)),
        np.array(unseen_movies['movie'])
    ], verbose=0)

    unseen_movies['predicted_rating'] = predictions

    # Top recommendations
    top_movies = unseen_movies.sort_values(
        by='predicted_rating',
        ascending=False
    ).head(5)

    return {
        "user_id": user_id,
        "recommendations": [
            {
                "title": row['title'],
                "predicted_rating": float(row['predicted_rating'])
            }
            for _, row in top_movies.iterrows()
        ]
    }