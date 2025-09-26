import csv
from src.predict import predict

def load_test_data(filename="data/test_hs_codes.csv"):
    texts = []
    labels = []
    with open(filename, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row['description'])
            labels.append(row['hs_code'])
    return texts, labels

def accuracy_score(y_true, y_pred):
    correct = sum(yt == yp for yt, yp in zip(y_true, y_pred))
    return correct / len(y_true)

def precision_recall_f1(y_true, y_pred, label):
    tp = sum(yt == yp == label for yt, yp in zip(y_true, y_pred))
    fp = sum(yt != label and yp == label for yt, yp in zip(y_true, y_pred))
    fn = sum(yt == label and yp != label for yt, yp in zip(y_true, y_pred))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, f1

def weighted_metrics(y_true, y_pred):
    labels = set(y_true)
    total = len(y_true)

    precision_sum = 0
    recall_sum = 0
    f1_sum = 0

    for label in labels:
        precision, recall, f1 = precision_recall_f1(y_true, y_pred, label)
        count = y_true.count(label)

        precision_sum += precision * count
        recall_sum += recall * count
        f1_sum += f1 * count

    precision_avg = precision_sum / total
    recall_avg = recall_sum / total
    f1_avg = f1_sum / total

    return precision_avg, recall_avg, f1_avg

def main():
    texts, labels = load_test_data('data/test_hs_codes.csv')
    predictions = [predict(text)['label'] for text in texts]

    acc = accuracy_score(labels, predictions)
    prec, rec, f1 = weighted_metrics(labels, predictions)

    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1-score: {f1:.4f}")

if __name__ == "__main__":
    main()
