"""LAB 10: EDA and basic preprocessing using the same Titanic dataset as Lab 9."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from download_data import DATA_DIR

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "train.csv")
print("LAB 10 - EXPLORATORY DATA ANALYSIS")

print("\n1. Shape:")
print(df.shape)

print("\n2. Columns:")
print(df.columns.tolist())

print("\n3. Data information:")
df.info()

print("\n4. Descriptive statistics:")
print(df.describe(include="all"))

print("\n5. Missing values:")
print(df.isnull().sum())

print("\n6. Duplicate rows:")
print(df.duplicated().sum())

print("\n7. Target distribution:")
print(df["Survived"].value_counts())

# At least one suitable plot; save it for submission evidence.
df["Survived"].value_counts().sort_index().plot(kind="bar")
plt.title("Titanic Passenger Survival Counts")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of passengers")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "lab10_survival_count.png", dpi=150)
plt.close()

# A second relationship plot for richer EDA evidence.
df.groupby("Sex")["Survived"].mean().plot(kind="bar")
plt.title("Survival Rate by Sex")
plt.xlabel("Sex")
plt.ylabel("Survival rate")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "lab10_survival_by_sex.png", dpi=150)
plt.close()

# Keep only the fields required by the lab's prediction task.
target = "Survived"
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
work = df[features + [target]].copy()
before_rows = len(work)

# Remove exact duplicate rows only when present.
duplicates_removed = int(work.duplicated().sum())
work = work.drop_duplicates()

# Simple, stated missing-value strategy for the Lab 10 cleaned copy.
numeric_cols = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical_cols = ["Sex", "Embarked"]

for col in numeric_cols:
    work[col] = pd.to_numeric(work[col], errors="coerce")
    work[col] = work[col].fillna(work[col].median())

for col in categorical_cols:
    mode_value = work[col].mode(dropna=True)
    fill_value = mode_value.iloc[0] if not mode_value.empty else "Unknown"
    work[col] = work[col].fillna(fill_value).astype(str)

# Save the cleaned data with readable categories. Later model scripts
# perform encoding inside a Pipeline to keep train/test preprocessing reproducible.
clean_path = DATA_DIR / "processed_train.csv"
work.to_csv(clean_path, index=False)

# Also provide a separate one-hot encoded copy as evidence of categorical encoding.
encoded = pd.get_dummies(work, columns=categorical_cols, drop_first=False)
encoded.to_csv(DATA_DIR / "processed_train_encoded.csv", index=False)

print("\nPREPROCESSING LOG")
print("Rows before cleaning:", before_rows)
print("Rows after cleaning:", len(work))
print("Exact duplicate rows removed:", duplicates_removed)
print("Missing numeric values: filled with each column's median.")
print("Missing categorical values: filled with each column's mode.")
print("Categorical columns encoded in processed_train_encoded.csv using one-hot encoding.")
print("Readable cleaned dataset saved to:", clean_path)
print("Encoded dataset saved to:", DATA_DIR / "processed_train_encoded.csv")
print("\nLab 10 plots saved in the outputs folder.")
