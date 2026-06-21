import pandas as pd
import matplotlib.pyplot as plt
import re

df = pd.read_csv('data/raw/complaints_sample.csv', low_memory=False)
print("Total rows:", df.shape[0])

# Count with and without narratives
total = len(df)
with_narrative = df['Consumer complaint narrative'].notna().sum()
without_narrative = total - with_narrative
print(f"With narrative: {with_narrative}")
print(f"Without narrative: {without_narrative}")

# Strict filter for 4 products
targets = ['Credit card', 'Credit card or prepaid card',
           'Checking or savings account',
           'Money transfer, virtual currency, or money service',
           'Payday loan, title loan, personal loan, or advance loan',
           'Personal loan', 'Savings account']

# Find matching products
product_map = {}
for p in df['Product'].unique():
    p_lower = str(p).lower()
    if 'credit card' in p_lower:
        product_map[p] = 'Credit Card'
    elif 'savings' in p_lower:
        product_map[p] = 'Savings Account'
    elif 'money transfer' in p_lower:
        product_map[p] = 'Money Transfer'
    elif 'personal loan' in p_lower or 'payday' in p_lower:
        product_map[p] = 'Personal Loan'

print("\nProducts mapped:")
for k, v in product_map.items():
    print(f"  {k} -> {v}")

# Filter
df = df[df['Product'].isin(product_map.keys())]
df['Product_Category'] = df['Product'].map(product_map)
print("\nAfter product filter:", len(df))

# Remove empty narratives
df = df[df['Consumer complaint narrative'].notna()]
df = df[df['Consumer complaint narrative'].str.strip() != '']
print("After narrative filter:", len(df))

# Word count
df['word_count'] = df['Consumer complaint narrative'].str.split().str.len()
print(f"Word count: min={df['word_count'].min()}, max={df['word_count'].max()}, avg={round(df['word_count'].mean(), 1)}")

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_narrative'] = df['Consumer complaint narrative'].apply(clean_text)

# Chart
df['Product_Category'].value_counts().plot(kind='barh', color='steelblue')
plt.title('Complaints by Product Category')
plt.xlabel('Count')
plt.tight_layout()
plt.savefig('reports/products.png', dpi=100)
print("Chart saved")

df.to_csv('data/filtered_complaints.csv', index=False)
print("Saved", len(df), "rows")
