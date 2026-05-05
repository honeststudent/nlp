from nltk.stem import PorterStemmer, SnowballStemmer

words = ["running", "runners", "easily", "learning", "connections"]

porter = PorterStemmer()
snowball = SnowballStemmer("english")

print("STEMMING COMPARISON")
print(f"{'Word':<15} {'Porter':<15} {'Snowball':<15}")
print("-" * 45)
for w in words:
    print(f"{w:<15} {porter.stem(w):<15} {snowball.stem(w):<15}")