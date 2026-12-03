
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import uuid

import redis
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import pipeline


MODEL_NAME = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"

classifier = None
redis_client = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier, redis_client

    print("Connecting to Redis...")

    redis_client = redis.Redis(
        host="redis",
        port=6379,
        decode_responses=True
    )

    redis_client.ping()
    print("Redis connected successfully!")

    print("Loading Hugging Face sentiment model...")

    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        top_k=None,
        device=-1
    )

    print("Sentiment model loaded successfully!")

    yield

    if redis_client:
        redis_client.close()

    classifier = None
    redis_client = None


app = FastAPI(
    title="SentimentFlow API",
    description="An AI-powered sentiment analysis API",
    version="1.0.0",
    lifespan=lifespan
)


class SentimentRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Text to analyse for sentiment"
    )


@app.get("/")
def home():
    return {
        "message": "Welcome to SentimentFlow API!",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": classifier is not None,
        "redis_connected": (
            redis_client is not None
            and redis_client.ping()
        )
    }


@app.post("/predict")
def predict_sentiment(request: SentimentRequest):

    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Sentiment model is not loaded"
        )

    try:
        predictions = classifier(request.text)[0]

        best_prediction = max(
            predictions,
            key=lambda item: item["score"]
        )

        scores = {
            item["label"].upper(): round(float(item["score"]), 4)
            for item in predictions
        }

        result = {
            "id": str(uuid.uuid4()),
            "text": request.text,
            "sentiment": best_prediction["label"].upper(),
            "confidence": round(
                float(best_prediction["score"]), 4
            ),
            "scores": scores,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

        # Store prediction in Redis.
        redis_client.lpush(
            "sentiment_history",
            json.dumps(result)
        )

        # Keep only the latest 100 reviews.
        redis_client.ltrim(
            "sentiment_history",
            0,
            99
        )

        return result

    except redis.RedisError:
        raise HTTPException(
            status_code=503,
            detail="Could not save prediction to Redis"
        )


@app.get("/history")
def get_history():

    try:
        records = redis_client.lrange(
            "sentiment_history",
            0,
            -1
        )

        history = [
            json.loads(record)
            for record in records
        ]

        return {
            "total": len(history),
            "history": history
        }

    except redis.RedisError:
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve review history from Redis"
        )
