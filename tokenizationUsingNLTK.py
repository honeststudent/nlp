import nltk
from nltk.tokenize import WhitespaceTokenizer, WordPunctTokenizer, TreebankWordTokenizer, TweetTokenizer, MWETokenizer
from nltk.stem import PorterStemmer, SnowballStemmer
from nltk.stem import WordNetLemmatizer

nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('averaged_perceptron_tagger')

# ── Sample Texts ──────────────────────────────────────────────────────────────
sample_text = "The runners are running fast. NLP is used in chatbots and sentiment analysis! Check https://nltk.org"
tweet_text  = "RT @DataScience: AI is amazing! 😊 #MachineLearning https://example.com"

print("Sample Text :", sample_text)
print("Tweet Text  :", tweet_text)

# ── PART 1: TOKENIZATION ──────────────────────────────────────────────────────
print("\n--- 1. Whitespace Tokenizer ---")
tokens_ws = WhitespaceTokenizer().tokenize(sample_text)
print(tokens_ws)

print("\n--- 2. WordPunct Tokenizer ---")
tokens_wp = WordPunctTokenizer().tokenize(sample_text)
print(tokens_wp)

print("\n--- 3. Treebank Tokenizer ---")
tokens_tb = TreebankWordTokenizer().tokenize(sample_text)
print(tokens_tb)

print("\n--- 4. Tweet Tokenizer ---")
tokens_tw = TweetTokenizer().tokenize(tweet_text)
print(tokens_tw)

print("\n--- 5. MWE Tokenizer ---")
mwe = MWETokenizer([('Natural', 'Language', 'Processing'), ('sentiment', 'analysis')], separator='_')
tokens_mwe = mwe.tokenize(tokens_tb)
print(tokens_mwe)

# ── PART 2: STEMMING ──────────────────────────────────────────────────────────
words = ['running', 'runners', 'easily', 'learning', 'connections']

porter   = PorterStemmer()
snowball = SnowballStemmer('english')

print("\n--- Stemming Comparison ---")
print(f"{'Word':<15} {'Porter':<15} {'Snowball':<15}")
print("-" * 45)
for w in words:
    print(f"{w:<15} {porter.stem(w):<15} {snowball.stem(w):<15}")

# ── PART 3: LEMMATIZATION ─────────────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()

words_pos = [('running','v'), ('geese','n'), ('better','a'), ('was','v'), ('fairly','r')]

print("\n--- Lemmatization ---")
print(f"{'Word':<15} {'POS':<10} {'Lemma':<15}")
print("-" * 40)
for word, pos in words_pos:
    print(f"{word:<15} {pos:<10} {lemmatizer.lemmatize(word, pos=pos):<15}")

# ── PART 4: FULL PIPELINE ─────────────────────────────────────────────────────
print("\n--- Full Pipeline on one sentence ---")
sentence = "The runners were running faster than they ran yesterday."
print("Original  :", sentence)

toks = TreebankWordTokenizer().tokenize(sentence)
print("Tokens    :", toks)
print("Porter    :", [porter.stem(t) for t in toks])
print("Snowball  :", [snowball.stem(t) for t in toks])
print("Lemmatize :", [lemmatizer.lemmatize(t, pos='v') for t in toks])