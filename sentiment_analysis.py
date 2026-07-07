import re
import pandas as pd
from textblob import TextBlob

# loading the dataset with utf-8-sig encoding because the CSV file may contain BOM
df = pd.read_csv("Train.csv", encoding="utf-8-sig")

# wanted to work with a smaller dataset, limited to the first 300 rows
df = df.head(300)

def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# applying the clean_text function to every row in the text column
df["clean_text"] = df["text"].apply(clean_text)

def get_polarity(text):
    # textblob returns a polarity score for the text, which is a float value 
    # between -1 (very negative) and +1 (very positive).
    return TextBlob(text).sentiment.polarity

# calculate the polarity for each cleaned text and store it in a new column called "polarity"
df["polarity"] = df["clean_text"].apply(get_polarity)

def label_sentiment(polarity):
    # label the sentiment based on the polarity score
    if polarity > 0.05:
        return "Positive"
    elif polarity < -0.05:
        return "Negative"
    else:
        return "Neutral"

# create a new column called "predicted_sentiment" that contains the sentiment label for each row based on the polarity score
df["predicted_sentiment"] = df["polarity"].apply(label_sentiment)

# showing a fewrows of the dataframe with the cleaned text, polarity score, and predicted sentiment.
print(df[["clean_text", "polarity", "predicted_sentiment"]].head())

# final statics
print("\nSentiment distribution:")
print(df["predicted_sentiment"].value_counts())