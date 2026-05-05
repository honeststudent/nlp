"""
PRACTICAL 3: Text Cleaning, Lemmatization, Stop Word Removal,
             Label Encoding & TF-IDF Representation
"""

import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk

nltk.download('punkt',                       quiet=True)
nltk.download('punkt_tab',                   quiet=True)
nltk.download('stopwords',                   quiet=True)
nltk.download('wordnet',                     quiet=True)
nltk.download('averaged_perceptron_tagger',  quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

# ── Dataset ───────────────────────────────────────────────────────────────────
texts = [
    "Machine Learning is AMAZING! Check out this article: http://example.com #AI #ML",
    "Natural Language Processing helps computers understand human language. Email: info@example.com",
    "Deep learning uses neural networks with MULTIPLE layers... It's revolutionary!!!",
    "Data Science combines statistics, programming & domain knowledge for insights.",
    "Python is the most popular language for AI development. Visit www.python.org",
    "The artificial intelligence revolution is transforming industries worldwide!",
    "Neural networks learn patterns from data through backpropagation algorithms.",
    "Big Data analytics requires distributed computing frameworks like Hadoop."
]

labels = ['ML', 'NLP', 'DL', 'DS', 'Programming', 'AI', 'DL', 'BigData']

print(f"Total documents : {len(texts)}")
print(f"Unique labels   : {set(labels)}\n")


# ── 1. TEXT CLEANING ──────────────────────────────────────────────────────────
print("=" * 60)
print("1. TEXT CLEANING")
print("=" * 60)

def clean_text(text):
    text = text.lower()                            # lowercase
    text = re.sub(r'http\S+|www\.\S+', '', text)  # remove URLs
    text = re.sub(r'\S+@\S+', '', text)            # remove emails
    text = re.sub(r'[@#]\w+', '', text)            # remove mentions/hashtags
    text = re.sub(r'[^a-z\s]', '', text)           # remove punctuation & digits
    text = re.sub(r'\s+', ' ', text).strip()       # remove extra spaces
    return text

cleaned_texts = [clean_text(t) for t in texts]

print("\nSample — Before vs After Cleaning:")
for i in range(3):
    print(f"\nDoc {i+1}:")
    print(f"  Before : {texts[i]}")
    print(f"  After  : {cleaned_texts[i]}")


# ── 2. LEMMATIZATION ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. LEMMATIZATION")
print("=" * 60)

lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(word):
    """Map POS tag to WordNet POS for better lemmatization."""
    from nltk.corpus import wordnet
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_map = {'J': wordnet.ADJ, 'N': wordnet.NOUN,
               'V': wordnet.VERB, 'R': wordnet.ADV}
    return tag_map.get(tag, wordnet.NOUN)

def lemmatize_text(text):
    words = word_tokenize(text)
    return ' '.join(lemmatizer.lemmatize(w, get_wordnet_pos(w)) for w in words)

lemmatized_texts = [lemmatize_text(t) for t in cleaned_texts]

print("\nSample — After Lemmatization:")
for i in range(3):
    print(f"  Doc {i+1}: {lemmatized_texts[i]}")


# ── 3. STOP WORD REMOVAL ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. STOP WORD REMOVAL")
print("=" * 60)

stop_words = set(stopwords.words('english'))

def remove_stopwords(text):
    return ' '.join(w for w in text.split() if w not in stop_words)

final_texts = [remove_stopwords(t) for t in lemmatized_texts]

print("\nSample — After Stop Word Removal:")
for i in range(3):
    print(f"  Doc {i+1}: {final_texts[i]}")


# ── 4. LABEL ENCODING ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. LABEL ENCODING")
print("=" * 60)

le = LabelEncoder()
encoded_labels = le.fit_transform(labels)

print("\nLabel Mapping:")
for orig, enc in zip(le.classes_, range(len(le.classes_))):
    print(f"  {orig:15s} -> {enc}")

print("\nEncoded labels for documents:")
for orig, enc in zip(labels, encoded_labels):
    print(f"  {orig:15s} -> {enc}")


# ── 5. TF-IDF REPRESENTATION ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("5. TF-IDF REPRESENTATION")
print("=" * 60)

tfidf = TfidfVectorizer(max_features=20)
tfidf_matrix = tfidf.fit_transform(final_texts)
feature_names = tfidf.get_feature_names_out()

tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=feature_names,
    index=[f'Doc{i+1}' for i in range(len(final_texts))]
)

print(f"\nMatrix shape : {tfidf_matrix.shape}")
print("\nTF-IDF Matrix:")
print(tfidf_df.to_string())

print("\nTop 5 terms per document:")
for i, row in tfidf_df.iterrows():
    top5 = row.nlargest(5)
    print(f"  {i}: {list(top5.index)}")


# ── Summary CSV ───────────────────────────────────────────────────────────────
output_df = pd.DataFrame({
    'original':         texts,
    'cleaned':          cleaned_texts,
    'lemmatized':       lemmatized_texts,
    'final':            final_texts,
    'label':            labels,
    'encoded_label':    encoded_labels
})
output_df.to_csv('preprocessed_texts.csv', index=False)
print("\nSaved: preprocessed_texts.csv")

print("\n" + "=" * 60)
print("PRACTICAL 3 COMPLETE")
print("=" * 60)