import nltk
from nltk.tokenize import (
    WhitespaceTokenizer,
    WordPunctTokenizer,
    TreebankWordTokenizer,
    TweetTokenizer,
    MWETokenizer,
)
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer

nltk.download("punkt", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

sample_text = "Natural Language Processing helps computers understand text. Machine learning is fun!"
tweet_text = "RT @DataSci: AI is amazing! #NLP https://example.com"

print("PRACTICAL 1: TOKENIZATION, STEMMING, LEMMATIZATION")
print("Sample Text:", sample_text)
print("Tweet Text :", tweet_text)

# --- Tokenization ---
print("\nTOKENIZATION")
tokens_ws = WhitespaceTokenizer().tokenize(sample_text)
tokens_wp = WordPunctTokenizer().tokenize(sample_text)
tokens_tb = TreebankWordTokenizer().tokenize(sample_text)
tokens_tw = TweetTokenizer().tokenize(tweet_text)

mwe = MWETokenizer(
    [("Natural", "Language", "Processing"), ("machine", "learning")],
    separator="_",
)
tokens_mwe = mwe.tokenize(tokens_tb)

print("1) Whitespace:", tokens_ws)
print("2) WordPunct:", tokens_wp)
print("3) Treebank:", tokens_tb)
print("4) Tweet    :", tokens_tw)
print("5) MWE      :", tokens_mwe)

# --- Stemming ---
print("\nSTEMMING")
words = ["running", "runners", "easily", "learning", "connections"]
porter = PorterStemmer()
snowball = SnowballStemmer("english")
print(f"{'Word':<15} {'Porter':<15} {'Snowball':<15}")
print("-" * 45)
for w in words:
    print(f"{w:<15} {porter.stem(w):<15} {snowball.stem(w):<15}")

# --- Lemmatization ---
print("\nLEMMATIZATION")
lemmatizer = WordNetLemmatizer()
words_pos = [
    ("running", "v"),
    ("geese", "n"),
    ("better", "a"),
    ("was", "v"),
    ("fairly", "r"),
]
print(f"{'Word':<15} {'POS':<8} {'Lemma':<15}")
print("-" * 40)
for word, pos in words_pos:
    print(f"{word:<15} {pos:<8} {lemmatizer.lemmatize(word, pos=pos):<15}")