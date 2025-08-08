import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, PolynomialFeatures

# Load your dataset
file_path = r'D:\INTERNSHIP\TASK04\KaggleV2-May-2016A.csv'  # ✅ <- update this as needed
df = pd.read_csv(file_path)
print("✅ Dataset Loaded:\n", df.head())

# ----------------------------
# 1. Data Handling with NumPy
# ----------------------------
print("\n--- NumPy Array ---")
arr = np.array([[1, 2, 3], [4, 5, 6]])
print("Array:\n", arr)
print("Mean of array:", np.mean(arr))

# ----------------------------
# 2. Data Cleaning & Manipulation
# ----------------------------
print("\n--- Data Cleaning ---")

# Convert blanks to NaN
df.replace('', np.nan, inplace=True)

# Fill missing values
for col in df.columns:
    if df[col].dtype in ['float64', 'int64']:
        df[col].fillna(df[col].mean(), inplace=True)
    else:
        df[col].fillna(df[col].mode()[0], inplace=True)

# Convert string numbers and handle non-numeric
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = pd.to_numeric(df[col], errors='ignore')

# Remove duplicates
df.drop_duplicates(inplace=True)

# ----------------------------
# 3. Visualization
# ----------------------------
print("\n--- Data Visualization ---")

# Matplotlib Histogram
df.select_dtypes(include=np.number).hist(bins=20, figsize=(15, 10))
plt.suptitle("Histograms (Matplotlib)")
plt.tight_layout()
plt.show()

# Seaborn Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap (Seaborn)")
plt.show()

# Plotly Scatter for first 2 numeric columns
num_cols = df.select_dtypes(include=np.number).columns
if len(num_cols) >= 2:
    fig = px.scatter(df, x=num_cols[0], y=num_cols[1], title="Scatter Plot (Plotly)")
    fig.show()

# ----------------------------
# 4. Feature Engineering
# ----------------------------
print("\n--- Feature Engineering ---")

# 1. Imputation (Handled above during cleaning)

# 2. Label Encoding
for col in df.select_dtypes(include='object').columns:
    if df[col].nunique() < 10:
        df[col + '_label'] = LabelEncoder().fit_transform(df[col])

# 3. One-Hot Encoding
df = pd.get_dummies(df, drop_first=True)

# 4. Feature Scaling
scaler_minmax = MinMaxScaler()
scaler_std = StandardScaler()
for col in df.select_dtypes(include=np.number).columns:
    df[col + '_minmax'] = scaler_minmax.fit_transform(df[[col]])
    df[col + '_standard'] = scaler_std.fit_transform(df[[col]])

# 5. Binning (example: on Age if exists)
if 'Age' in df.columns:
    df['Age_Bin'] = pd.cut(df['Age'], bins=[0, 20, 40, 60, 100], labels=['Teen', 'Adult', 'Middle-aged', 'Senior'])

# 6. Feature Creation (example: BMI if Height & Weight)
if all(col in df.columns for col in ['Height', 'Weight']):
    df['BMI'] = df['Weight'] / (df['Height'] ** 2)

# 7. Log Transformation (on numeric with positive values)
for col in df.select_dtypes(include=np.number).columns:
    if (df[col] > 0).all():
        df[col + '_log'] = np.log(df[col])

# 8. Interaction Features (Height * Weight)
if all(col in df.columns for col in ['Height', 'Weight']):
    df['HW_Interaction'] = df['Height'] * df['Weight']

# 9. Polynomial Features
if len(num_cols) > 0:
    poly = PolynomialFeatures(degree=2, include_bias=False)
    poly_df = poly.fit_transform(df[num_cols])
    poly_names = poly.get_feature_names_out(num_cols)
    df_poly = pd.DataFrame(poly_df, columns=poly_names)
    df = pd.concat([df, df_poly], axis=1)

# 10. Target Encoding (example: mean encoding of a categorical feature)
for col in df.select_dtypes(include='object').columns:
    if col != 'target' and 'target' in df.columns:
        means = df.groupby(col)['target'].mean()
        df[col + '_target_enc'] = df[col].map(means)

# 11. Date-Time Feature Engineering
for col in df.columns:
    if 'date' in col.lower():
        try:
            df[col] = pd.to_datetime(df[col])
            df[col + '_year'] = df[col].dt.year
            df[col + '_month'] = df[col].dt.month
            df[col + '_day'] = df[col].dt.day
            df[col + '_weekday'] = df[col].dt.day_name()
        except Exception as e:
            print(f"Skipping datetime parsing on {col} due to error: {e}")

# 12. Text Feature Engineering
for col in df.select_dtypes(include='object').columns:
    df[col + '_char_count'] = df[col].apply(lambda x: len(str(x)))
    df[col + '_word_count'] = df[col].apply(lambda x: len(str(x).split()))

# ----------------------------
# Done
# ----------------------------
print("\n✅ Processed DataFrame Shape:", df.shape)
print("✅ Sample DataFrame:\n", df.head())
