from utils.load_data import load_data
from collections import Counter, defaultdict
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from utils.tokenizer import tokenizer

def calculate_priors(Y):
    print("Calculating priors...")
    counts = Counter(Y)
    n = len(Y)
    priors = {label: counts[label] / n for label in counts}
    return priors

def build_vocabulary_tfidf(X, Y, ngram_range=(1,2)):
    print("Building vocabulary and calculating TF-IDF weighted word occurrences...")

    # Flatten text back to strings for TfidfVectorizer input
    texts = [' '.join(tokens) for tokens in X]

    # Initialize vectorizer for n-grams and tf-idf
    vectorizer = TfidfVectorizer(
        tokenizer=tokenizer,
        lowercase=False,    # disable because your tokenizer lowercases
        ngram_range=(1, 2), # adjust as you want for n-grams
        token_pattern=None  # must be None if using custom tokenizer
    )
    raw_texts = [' '.join(tokens) for tokens in X]
    tfidf_matrix = vectorizer.fit_transform(raw_texts)
    feature_names = vectorizer.get_feature_names_out()

    # Initialize counts dictionary per label
    word_counts_table = defaultdict(lambda: defaultdict(float))
    total_tfidf_per_label = defaultdict(float)

    # Aggregate tf-idf weights by label
    for idx, label in enumerate(Y):
        row = tfidf_matrix.getrow(idx)
        for col_idx in row.indices:
            token = feature_names[col_idx]
            weight = row[0, col_idx]
            word_counts_table[label][token] += weight
            total_tfidf_per_label[label] += weight

    vocab = set(feature_names)

    print(f"Vocabulary size (n-grams): {len(vocab)}")

    return word_counts_table, total_tfidf_per_label, vocab

def save_model(priors, vocab, word_counts_table, total_tokens_per_label):
    print("Saving model data to JSON...")
    
    data_to_save = {
        "priors": priors,
        "vocab": list(vocab),
        "word_counts_table": {label: dict(counter) for label, counter in word_counts_table.items()},
        "total_tokens_per_label": total_tokens_per_label
    }

    with open('models/model_data.json', 'w', encoding='utf-8') as f:
        json.dump(data_to_save, f, ensure_ascii=False, separators=(',', ':'))
        
    print("Done")

if __name__ == "__main__":
    X, Y = load_data()
    priors = calculate_priors(Y)
    word_counts_table, total_tokens_per_label, vocab = build_vocabulary_tfidf(X, Y)
    save_model(priors, vocab, word_counts_table, total_tokens_per_label)
