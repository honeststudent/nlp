"""
PRACTICAL 4: Named Entity Recognition (NER) System
- Extract entities from news / social media text
- Measure Accuracy, Precision, Recall, F1-Score
"""

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import spacy
import nltk
from nltk import ne_chunk, pos_tag, word_tokenize
from nltk.tree import Tree
import warnings
warnings.filterwarnings('ignore')

# ── Downloads ─────────────────────────────────────────────────────────────────
for r in ['punkt', 'punkt_tab', 'averaged_perceptron_tagger',
          'averaged_perceptron_tagger_eng', 'maxent_ne_chunker',
          'maxent_ne_chunker_tab', 'words']:
    nltk.download(r, quiet=True)

# Load spaCy model
try:
    nlp = spacy.load('en_core_web_sm')
except OSError:
    import subprocess
    subprocess.run(['python', '-m', 'spacy', 'download', 'en_core_web_sm'])
    nlp = spacy.load('en_core_web_sm')

print("spaCy model loaded.\n")


# ── Dataset (news + social media style) ───────────────────────────────────────
texts = [
    "Apple CEO Tim Cook announced the new iPhone in Cupertino.",
    "Elon Musk tweeted about Tesla from Palo Alto yesterday.",
    "OpenAI released GPT-4 in San Francisco, led by Sam Altman.",
    "NASA launched Artemis from Kennedy Space Center in Florida."
]


# ── 1. spaCy NER ───────────────────────────────────────────────────────────────
print("=" * 60)
print("1. spaCy NER")
print("=" * 60)

def extract_spacy(text):
    doc = nlp(text)
    return [{'text': ent.text, 'label': ent.label_} for ent in doc.ents]

print("\nEntities extracted per document:\n")
all_spacy_entities = []
for i, text in enumerate(texts, 1):
    entities = extract_spacy(text)
    all_spacy_entities.append(entities)
    print(f"Doc {i}: {text[:70]}...")
    for e in entities:
        print(f"   [{e['label']:12s}]  {e['text']}")
    print()


# ── 2. NLTK NER ───────────────────────────────────────────────────────────────
print("=" * 60)
print("2. NLTK NER")
print("=" * 60)

def extract_nltk(text):
    tokens = word_tokenize(text)
    pos_tags = pos_tag(tokens)
    chunks = ne_chunk(pos_tags)
    entities = []
    for chunk in chunks:
        if isinstance(chunk, Tree):
            entity_text = ' '.join(token for token, pos in chunk.leaves())
            entities.append({'text': entity_text, 'label': chunk.label()})
    return entities

print("\nEntities extracted per document:\n")
for i, text in enumerate(texts, 1):
    entities = extract_nltk(text)
    print(f"Doc {i}: {text[:70]}...")
    for e in entities:
        print(f"   [{e['label']:12s}]  {e['text']}")
    print()


# ── 3. METRICS (spaCy predictions vs manual ground truth) ─────────────────────
print("=" * 60)
print("3. EVALUATION METRICS")
print("=" * 60)

# Manual ground truth — (entity_text_lowercase, label)
ground_truth = [
    {('apple', 'ORG'), ('tim cook', 'PERSON'), ('cupertino', 'GPE')},
    {('elon musk', 'PERSON'), ('tesla', 'ORG'), ('palo alto', 'GPE')},
    {('openai', 'ORG'), ('san francisco', 'GPE'), ('sam altman', 'PERSON')},
    {('nasa', 'ORG'), ('kennedy space center', 'FAC'), ('florida', 'GPE')}
]

true_labels = []
pred_labels = []

for spacy_ents, true_set in zip(all_spacy_entities, ground_truth):
    pred_set = {(e['text'].lower(), e['label']) for e in spacy_ents}
    all_ents  = pred_set | true_set  # union of all entities seen

    for ent in all_ents:
        pred_labels.append(ent[1] if ent in pred_set else 'O')
        true_labels.append(ent[1] if ent in true_set else 'O')

# Overall metrics
acc = accuracy_score(true_labels, pred_labels)
prec, rec, f1, _ = precision_recall_fscore_support(
    true_labels, pred_labels, average='weighted', zero_division=0
)

print(f"\nOverall Metrics (weighted average):")
print(f"  Accuracy  : {acc:.4f}")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1-Score  : {f1:.4f}")

print("\nPer-Class Report:")
print(classification_report(true_labels, pred_labels, zero_division=0))


# ── Summary ───────────────────────────────────────────────────────────────────
flat_ents = [e for doc in all_spacy_entities for e in doc]
entity_type_counts = {}
for e in flat_ents:
    entity_type_counts[e['label']] = entity_type_counts.get(e['label'], 0) + 1

print("=" * 60)
print("ENTITY TYPE SUMMARY (spaCy)")
print("=" * 60)
for label, count in sorted(entity_type_counts.items(), key=lambda x: -x[1]):
    print(f"  {label:12s}: {count}")

print(f"\nTotal entities extracted : {len(flat_ents)}")
print(f"Unique entity types      : {len(entity_type_counts)}")

print("\n" + "=" * 60)
print("PRACTICAL 4 COMPLETE")
print("=" * 60)