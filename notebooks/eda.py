import pandas as pd
import matplotlib.pyplot as plt
import re

df = pd.read_csv('data/raw/complaints_sample.csv', low_memory=False)
print("Total rows:", df.shape[0])

# Keep only rows with narratives
df = df[df['Consumer complaint narrative'].notna()]
df = df[df['Consumer complaint narrative'].str.strip() != '']
print("With narratives:", len(df))

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_narrative'] = df['Consumer complaint narrative'].apply(clean_text)
df['word_count'] = df['clean_narrative'].str.split().str.len()

print("Word count: min", df['word_count'].min(), "max", df['word_count'].max(), "avg", round(df['word_count'].mean(), 1))

# Products
print("\nProducts:")
print(df['Product'].value_counts())

# Chart
df['Product'].value_counts().head(10).plot(kind='barh', color='steelblue')
plt.title('Complaints by Product')
plt.tight_layout()
plt.savefig('reports/products.png', dpi=100)
print("Chart saved")

# Save
df.to_csv('data/filtered_complaints.csv', index=False)
print("Saved", len(df), "rows")
