import csv
from tqdm import tqdm
from utils.tokenizer import tokenizer
import pandas as pd

DATASET_PATH = "data/harmonized-system.csv"
texts = []
hs_codes = []

def load_data(dataset=DATASET_PATH):
    print("Reading and processing file lines...")
    with open(dataset, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in tqdm(reader, desc="Reading lines"):
            if row['level'] == '6':
                hs_codes.append(row['hscode'])
                texts.append(row['description'].strip())
    
    print("Processing text data...")
    X = [tokenizer(text) for text in tqdm(texts, desc="Text processing")]
    Y = hs_codes
    
    return X, Y

def save_data(X, Y, output_path='data/processed_hs_data.csv'):
    # Join tokens back into cleaned description strings
    descriptions = [' '.join(tokens) for tokens in X]

    # Create a pandas DataFrame
    df = pd.DataFrame({
        'hscode': Y,
        'description': descriptions
    })

    # Save to CSV
    df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"Processed data saved to {output_path}")

if __name__ == "__main__":
    X, Y = load_data()
    save_data(X, Y)
