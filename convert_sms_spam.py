import pandas as pd

# Original downloaded file
input_path = "part2_text_classification/data/SMSSpamCollection"
output_path = "part2_text_classification/data/dataset.csv"

# Load tab-separated file (no header)
df = pd.read_csv(input_path, sep="\t", header=None, names=["label", "text"])

# Save as proper CSV
df.to_csv(output_path, index=False, encoding="utf-8")

print("✅ Converted to dataset.csv with columns:", df.columns.tolist())
print(df.head())
