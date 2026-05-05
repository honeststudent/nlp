import nltk
from nltk.stem import WordNetLemmatizer

nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

lemmatizer = WordNetLemmatizer()

words_pos = [
    ("running", "v"),
    ("geese", "n"),
    ("better", "a"),
    ("was", "v"),
    ("fairly", "r"),
]

print("LEMMATIZATION")
print(f"{'Word':<15} {'POS':<8} {'Lemma':<15}")
print("-" * 40)
for word, pos in words_pos:
    print(f"{word:<15} {pos:<8} {lemmatizer.lemmatize(word, pos=pos):<15}")