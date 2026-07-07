# i2i Academy - NLP Assignment (Sentiment Analysis)

Sentiment analysis on IMDB movie reviews using Python, Pandas, and TextBlob.

## Overview
This project loads a dataset of English movie reviews, cleans the text,
calculates a sentiment polarity score for each review using a pre-trained
NLP library (TextBlob), and labels each review as Positive, Negative, or
Neutral. It then prints the final sentiment distribution.

## Pipeline
1. **Load data** – Read the first 300 reviews from `Train.csv` with Pandas.
2. **Clean text** – Lowercase, remove punctuation and digits, normalize spaces.
3. **Score sentiment** – Compute a polarity score (-1 to +1) with TextBlob.
4. **Label** – Convert scores into Positive / Negative / Neutral using a
   small neutral band around zero.
5. **Report** – Print the count of each sentiment class.

## Requirements
See `requirements.txt`. Install with:
pip install -r requirements.txt
python -m textblob.download_corpora

## Usage
python sentiment_analysis.py

## Dataset
IMDB movie reviews (CSV format). Only the `text` column is used;
the first 300 rows are analyzed.