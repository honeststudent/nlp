import nltk
from nltk.tokenize import (
    WhitespaceTokenizer,
    WordPunctTokenizer,
    TreebankWordTokenizer,
    TweetTokenizer,
    MWETokenizer,
)

nltk.download("punkt", quiet=True)

sample_text = "Natural Language Processing helps computers understand text. Machine learning is fun!"
tweet_text = "RT @DataSci: AI is amazing! #NLP https://example.com"

print("TOKENIZATION EXAMPLES")
print("Sample Text:", sample_text)
print("Tweet Text :", tweet_text)

# 1) Whitespace
tokens_ws = WhitespaceTokenizer().tokenize(sample_text)
print("\n1. Whitespace:")
print(tokens_ws)

# 2) Punctuation-based
tokens_wp = WordPunctTokenizer().tokenize(sample_text)
print("\n2. WordPunct:")
print(tokens_wp)

# 3) Treebank
tokens_tb = TreebankWordTokenizer().tokenize(sample_text)
print("\n3. Treebank:")
print(tokens_tb)

# 4) Tweet
tokens_tw = TweetTokenizer().tokenize(tweet_text)
print("\n4. Tweet:")
print(tokens_tw)

# 5) MWE
mwe = MWETokenizer(
    [("Natural", "Language", "Processing"), ("machine", "learning")],
    separator="_",
)
tokens_mwe = mwe.tokenize(tokens_tb)
print("\n5. MWE:")
print(tokens_mwe)