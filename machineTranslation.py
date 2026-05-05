"""
PRACTICAL: Machine Translation - English <-> Indian Languages
"""

from deep_translator import GoogleTranslator

# ── Supported Languages ───────────────────────────────────────────────────────
LANGUAGES = {
    'hi': 'Hindi',
    'mr': 'Marathi',
    'ta': 'Tamil',
    'bn': 'Bengali',
    'te': 'Telugu'
}

# ── Sample Public Information Content ────────────────────────────────────────
public_content = [
    "Drink clean water to stay healthy.",
    "Wash your hands before eating food.",
    "Vaccines protect children from diseases.",
    "Education is the right of every child.",
    "Save electricity to protect the environment."
]

# ── Translation Function ──────────────────────────────────────────────────────
def translate(text, source, target):
    try:
        return GoogleTranslator(source=source, target=target).translate(text)
    except Exception as e:
        return f"[Error: {e}]"

# ── 1. English → All Indian Languages ────────────────────────────────────────
print("=" * 60)
print("1. ENGLISH → INDIAN LANGUAGES")
print("=" * 60)

for sentence in public_content:
    print(f"\nEN: {sentence}")
    for code, name in LANGUAGES.items():
        translated = translate(sentence, 'en', code)
        print(f"  {name:<10}: {translated}")

# ── 2. Indian Language → English (Back Translation) ──────────────────────────
print("\n" + "=" * 60)
print("2. INDIAN LANGUAGE → ENGLISH (Back Translation)")
print("=" * 60)

hindi_sentences = [
    "स्वच्छ पानी पीने से स्वास्थ्य अच्छा रहता है।",
    "बच्चों को शिक्षा का अधिकार है।",
    "पर्यावरण की रक्षा करना हमारा कर्तव्य है।"
]

for sentence in hindi_sentences:
    translated = translate(sentence, 'hi', 'en')
    print(f"\nHindi  : {sentence}")
    print(f"English: {translated}")

# ── 3. Indian Language → Indian Language ─────────────────────────────────────
print("\n" + "=" * 60)
print("3. HINDI → MARATHI & TAMIL")
print("=" * 60)

hindi_text = "सभी नागरिकों को मतदान करना चाहिए।"
print(f"\nHindi  : {hindi_text}")
print(f"Marathi: {translate(hindi_text, 'hi', 'mr')}")
print(f"Tamil  : {translate(hindi_text, 'hi', 'ta')}")

# ── 4. Round-Trip Accuracy Test ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. ROUND-TRIP TEST (EN → Language → EN)")
print("=" * 60)

test_sentence = "Clean drinking water is essential for good health."
print(f"\nOriginal: {test_sentence}\n")
print(f"{'Language':<12} {'Translated':<45} {'Back to English'}")
print("-" * 90)

for code, name in LANGUAGES.items():
    mid = translate(test_sentence, 'en', code)
    back = translate(mid, code, 'en')
    print(f"{name:<12} {mid:<45} {back}")