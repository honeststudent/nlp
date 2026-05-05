import nltk
from nltk.tokenize import sent_tokenize
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob

nltk.download('punkt', quiet=True)
nltk.download('vader_lexicon', quiet=True)

sentences = [
    "I love this product, it is absolutely amazing!",
    "The weather today is okay, nothing special.",
    "This is the worst experience I have ever had."
]

# ── 1. VADER ─────────────────────────────────────────────────────────────────
print("1. VADER SENTIMENT")
print("-" * 45)

sia = SentimentIntensityAnalyzer()

for sent in sentences:
    scores = sia.polarity_scores(sent)
    if scores['compound'] >= 0.05:
        label = "POSITIVE"
    elif scores['compound'] <= -0.05:
        label = "NEGATIVE"
    else:
        label = "NEUTRAL"
    print(f"Text     : {sent}")
    print(f"Scores   : pos={scores['pos']:.2f}  neu={scores['neu']:.2f}  neg={scores['neg']:.2f}  compound={scores['compound']:.2f}")
    print(f"Sentiment: {label}\n")

# ── 2. TextBlob ───────────────────────────────────────────────────────────────
print("2. TEXTBLOB SENTIMENT")
print("-" * 45)

for sent in sentences:
    blob = TextBlob(sent)
    pol  = blob.sentiment.polarity
    subj = blob.sentiment.subjectivity
    if pol > 0:
        label = "POSITIVE"
    elif pol < 0:
        label = "NEGATIVE"
    else:
        label = "NEUTRAL"
    print(f"Text        : {sent}")
    print(f"Polarity    : {pol:.2f}   Subjectivity: {subj:.2f}")
    print(f"Sentiment   : {label}\n")
