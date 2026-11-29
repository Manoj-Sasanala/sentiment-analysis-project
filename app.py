import pickle

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import uvicorn

from utils.preprocess import clean_text

app = FastAPI(title="Sentiment Analysis API")
templates = Jinja2Templates(directory="templates")

with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


class ReviewRequest(BaseModel):
    review: str


def predict_sentiment(review: str) -> tuple[str, float]:
    cleaned_review = clean_text(review)
    vector_input = vectorizer.transform([cleaned_review])
    prediction = str(model.predict(vector_input)[0])
    confidence = round(float(model.predict_proba(vector_input).max() * 100), 2)
    return prediction, confidence


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"prediction": None, "confidence": None},
    )


@app.post("/", response_class=HTMLResponse)
async def analyze_form(request: Request, review: str = Form(...)):
    prediction, confidence = predict_sentiment(review)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"prediction": prediction, "confidence": confidence},
    )


@app.post("/api/predict")
async def analyze_json(payload: ReviewRequest):
    prediction, confidence = predict_sentiment(payload.review)
    return {"sentiment": prediction, "confidence": confidence}


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
