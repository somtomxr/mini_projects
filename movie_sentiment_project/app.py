import gradio as gr
import joblib
from bs4 import BeautifulSoup
import requests
import re
import pandas as pd

# Load your trained model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Simple text cleaning (no NLTK)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)  # remove punctuation & numbers
    text = re.sub(r'\s+', ' ', text).strip()  # remove extra spaces
    return text

# Scrape first page of Rotten Tomatoes reviews
def get_reviews(movie_slug):
    url = f"https://www.rottentomatoes.com/m/{movie_slug}/reviews?type=top_critics&page=1"
    res = requests.get(url, headers={"User-Agent":"Mozilla/5.0"})
    soup = BeautifulSoup(res.text, "html.parser")
    reviews = [rb.get_text(strip=True) for rb in soup.select("p.review-text")]
    return reviews

# Gradio function
def analyze_movie(movie_slug):
    reviews = get_reviews(movie_slug)
    if not reviews:
        return "No reviews found. Check the movie slug."
    
    reviews_clean = [clean_text(r) for r in reviews]
    reviews_vec = vectorizer.transform(reviews_clean)
    predictions = model.predict(reviews_vec)
    
    df = pd.DataFrame({"Review": reviews, "Predicted Sentiment": predictions})
    summary = df["Predicted Sentiment"].value_counts().to_dict()
    
    return df.head(10), summary

# Gradio interface
iface = gr.Interface(
    fn=analyze_movie,
    inputs=gr.Textbox(label="Enter Rotten Tomatoes Movie Slug"),
    outputs=[gr.Dataframe(), gr.JSON()],
    title="🎬 Movie Review Sentiment Analyzer",
    description="Enter a movie slug (e.g., 'the_conjuring_last_rites') to analyze top critics' reviews."
)

iface.launch(share=True)
