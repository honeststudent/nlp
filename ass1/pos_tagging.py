import nltk
from nltk.tokenize import word_tokenize
from nltk import pos_tag

nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

text = "John is eating a delicious apple in the beautiful garden yesterday."

print("Text:", text)

# Tokenize and POS Tag
words = word_tokenize(text)
tags  = pos_tag(words)

print("\nPOS Tags:")
print(f"{'Word':<15} {'Tag'}")
print("-" * 25)
for word, tag in tags:
    print(f"{word:<15} {tag}")