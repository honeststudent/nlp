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

nltk.download('punkt',                          quiet=True)
nltk.download('punkt_tab',                      quiet=True)
nltk.download('stopwords',                      quiet=True)
nltk.download('wordnet',                        quiet=True)
nltk.download('averaged_perceptron_tagger',     quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

# ── Dataset ───────────────────────────────────────────────────────────────────
texts = [
    "Machine Learning is AMAZING! Check http://example.com #ML",
    "Natural Language Processing helps computers understand language.",
    "Deep learning uses neural networks with multiple layers!!!",
    "Python is popular for AI and data science. Visit www.python.org",
]

labels = ['ML', 'NLP', 'DL', 'AI']

print(f"Total documents : {len(texts)}")
print(f"Unique labels   : {set(labels)}\n")


# ── 1. TEXT CLEANING ──────────────────────────────────────────────────────────
print("=" * 60)
print("1. TEXT CLEANING")
print("=" * 60)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', '', text)  # remove URLs
    text = re.sub(r'\S+@\S+', '', text)            # remove emails
    text = re.sub(r'[@#]\w+', '', text)            # remove mentions/hashtags
    text = re.sub(r'[^a-z\s]', '', text)           # remove punctuation & digits
    text = re.sub(r'\s+', ' ', text).strip()       # remove extra spaces
    return text

cleaned_texts = [clean_text(t) for t in texts]

print("\nBefore vs After Cleaning:")
for i in range(len(texts)):
    print(f"\nDoc {i+1}:")
    print(f"  Before : {texts[i]}")
    print(f"  After  : {cleaned_texts[i]}")


# ── 2. LEMMATIZATION ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. LEMMATIZATION")
print("=" * 60)

lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(word):
    from nltk.corpus import wordnet
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_map = {'J': wordnet.ADJ, 'N': wordnet.NOUN,
               'V': wordnet.VERB, 'R': wordnet.ADV}
    return tag_map.get(tag, wordnet.NOUN)

def lemmatize_text(text):
    words = word_tokenize(text)
    return ' '.join(lemmatizer.lemmatize(w, get_wordnet_pos(w)) for w in words)

lemmatized_texts = [lemmatize_text(t) for t in cleaned_texts]

print("\nAfter Lemmatization:")
for i, t in enumerate(lemmatized_texts):
    print(f"  Doc {i+1}: {t}")


# ── 3. STOP WORD REMOVAL ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. STOP WORD REMOVAL")
print("=" * 60)

stop_words = set(stopwords.words('english'))

def remove_stopwords(text):
    return ' '.join(w for w in text.split() if w not in stop_words)

final_texts = [remove_stopwords(t) for t in lemmatized_texts]

print("\nAfter Stop Word Removal:")
for i, t in enumerate(final_texts):
    print(f"  Doc {i+1}: {t}")


# ── 4. LABEL ENCODING ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. LABEL ENCODING")
print("=" * 60)

le = LabelEncoder()
encoded_labels = le.fit_transform(labels)

print("\nLabel Mapping:")
for orig, enc in zip(le.classes_, range(len(le.classes_))):
    print(f"  {orig:15s} -> {enc}")

print("\nEncoded labels:")
for orig, enc in zip(labels, encoded_labels):
    print(f"  {orig:15s} -> {enc}")


# ── 5. TF-IDF REPRESENTATION ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("5. TF-IDF REPRESENTATION")
print("=" * 60)

tfidf = TfidfVectorizer(max_features=15)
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

print("\nTop 3 terms per document:")
for i, row in tfidf_df.iterrows():
    print(f"  {i}: {list(row.nlargest(3).index)}")


# ── Summary CSV ───────────────────────────────────────────────────────────────
output_df = pd.DataFrame({
    'original':      texts,
    'cleaned':       cleaned_texts,
    'lemmatized':    lemmatized_texts,
    'final':         final_texts,
    'label':         labels,
    'encoded_label': encoded_labels
})
output_df.to_csv('preprocessed_texts.csv', index=False)
print("\nSaved: preprocessed_texts.csv")

print("\n" + "=" * 60)
print("PRACTICAL 3 COMPLETE")
print("=" * 60)
