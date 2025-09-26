import json
import math
from utils.tokenizer import tokenizer

# Load model once
with open('models/model_data.json') as f:
    loaded_data = json.load(f)

priors = loaded_data["priors"]
vocab = set(loaded_data["vocab"])
word_counts_table = loaded_data["word_counts_table"]
total_tokens_per_label = loaded_data["total_tokens_per_label"]

def predict(txt: str) -> dict:
    labels = priors.keys()  # dynamically get all labels
    tokens = tokenizer(txt)

    log_probs = {}
    for label in labels:
        # Start with log prior
        log_prob = math.log(priors[label])
        
        # Add log likelihood for each token
        denom = len(vocab) + total_tokens_per_label[label]
        for token in tokens:
            word_count = word_counts_table[label].get(token, 0)
            prob = (word_count + 1) / denom  # Laplace smoothing
            log_prob += math.log(prob)
        
        log_probs[label] = log_prob

    # Convert back from log-space for confidence normalization
    max_label = max(log_probs, key=log_probs.get)
    exp_probs = {label: math.exp(lp) for label, lp in log_probs.items()}
    total = sum(exp_probs.values())
    confidence = exp_probs[max_label] / total * 100

    return {
        'label': max_label,
        'confidence': f"{confidence:.2f}%"
    }

if __name__ == "__main__":
    print(predict("Mosaics; executed entirely by hand, other than drawings of heading no. 4906, of an age not exceeding 100 years"))