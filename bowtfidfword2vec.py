"""
PRACTICAL 2: BOW, TF-IDF & Word2Vec
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ── Sample Documents ──────────────────────────────────────────────────────────
documents = [
    "Machine learning is a subset of artificial intelligence that enables systems to learn from data",
    "Deep learning uses neural networks with multiple layers to process complex patterns",
    "Natural language processing helps computers understand and generate human language",
    "Data science combines statistics, programming, and domain knowledge to extract insights",
    "Artificial intelligence and machine learning are transforming various industries worldwide",
    "Python is the most popular programming language for machine learning and data science",
    "Neural networks are inspired by the structure of the human brain",
    "Big data analytics requires distributed computing frameworks like Hadoop and Spark"
]

print(f"Total documents: {len(documents)}\n")


# ── 1. BAG OF WORDS ───────────────────────────────────────────────────────────
print("=" * 60)
print("1. BAG OF WORDS")
print("=" * 60)

bow_vectorizer = CountVectorizer()
bow_matrix = bow_vectorizer.fit_transform(documents)
feature_names = bow_vectorizer.get_feature_names_out()

# Count occurrence
bow_df = pd.DataFrame(
    bow_matrix.toarray(),
    columns=feature_names,
    index=[f'Doc{i+1}' for i in range(len(documents))]
)

# Normalized count occurrence
bow_norm = bow_matrix.toarray().astype(float)
bow_norm = bow_norm / bow_norm.sum(axis=1, keepdims=True)
bow_norm_df = pd.DataFrame(
    bow_norm,
    columns=feature_names,
    index=[f'Doc{i+1}' for i in range(len(documents))]
)

print(f"Vocabulary size : {len(feature_names)}")
print(f"Matrix shape    : {bow_matrix.shape}")

print("\nCount Occurrence (first 3 docs, first 10 words):")
print(bow_df.iloc[:3, :10].to_string())

print("\nNormalized Count (first 3 docs, first 10 words):")
print(bow_norm_df.iloc[:3, :10].to_string())


# ── 2. TF-IDF ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. TF-IDF")
print("=" * 60)

tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(documents)
tfidf_features = tfidf_vectorizer.get_feature_names_out()

tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=tfidf_features,
    index=[f'Doc{i+1}' for i in range(len(documents))]
)

idf_values = dict(zip(tfidf_features, tfidf_vectorizer.idf_))

print(f"Vocabulary size : {len(tfidf_features)}")
print(f"Matrix shape    : {tfidf_matrix.shape}")

print("\nTF-IDF Scores (first 3 docs, first 10 words):")
print(tfidf_df.iloc[:3, :10].to_string())

print("\nTop 10 Terms by IDF (higher = rarer = more important):")
for term, idf in sorted(idf_values.items(), key=lambda x: x[1], reverse=True)[:10]:
    print(f"  {term:20s}: {idf:.4f}")


# ── 3. WORD2VEC ───────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. WORD2VEC EMBEDDINGS")
print("=" * 60)

# Tokenize
tokenized_docs = [word_tokenize(doc.lower()) for doc in documents]

# Train Word2Vec (CBOW: sg=0)
w2v_model = Word2Vec(
    sentences=tokenized_docs,
    vector_size=100,
    window=5,
    min_count=1,
    workers=4,
    sg=0
)

print(f"Vocabulary size  : {len(w2v_model.wv)}")
print(f"Vector dimensions: 100")

# Create document vectors (mean of word vectors)
doc_vectors = []
for tokens in tokenized_docs:
    vecs = [w2v_model.wv[w] for w in tokens if w in w2v_model.wv]
    doc_vectors.append(np.mean(vecs, axis=0) if vecs else np.zeros(100))
doc_vectors = np.array(doc_vectors)

print(f"\nDocument vectors shape: {doc_vectors.shape}")
print("\nSample vector — Doc1 (first 10 dimensions):")
print(doc_vectors[0, :10])

# Word similarity examples
print("\nWord Similarity Examples:")
for word in ['machine', 'learning', 'data']:
    if word in w2v_model.wv:
        similar = w2v_model.wv.most_similar(word, topn=3)
        print(f"\n  Words similar to '{word}':")
        for sim_word, score in similar:
            print(f"    {sim_word:15s}: {score:.4f}")

print("\n" + "=" * 60)
print("PRACTICAL 2 COMPLETE")
print("=" * 60)