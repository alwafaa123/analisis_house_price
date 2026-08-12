import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =====================================================================
# 1. LOAD DATASET & PREPROCESSING
# =====================================================================
print("[*] Membaca dataset...")
base_dir = Path(__file__).resolve().parent
csv_path = base_dir / 'house_price_regression_dataset.csv'
df = pd.read_csv(csv_path)

print(f"Dataset berhasil dibaca: {len(df)} baris, {len(df.columns)} kolom")
print(df.head())

# =====================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA) & VISUALIZATION
# =====================================================================
print("[*] Menghasilkan grafik EDA...")

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
sns.histplot(df['House_Price'], bins=25, kde=True, color='royalblue')
plt.title('Distribusi Harga Rumah')
plt.xlabel('House Price')
plt.ylabel('Jumlah')

plt.subplot(1, 2, 2)
sns.scatterplot(data=df, x='Square_Footage', y='House_Price', hue='Neighborhood_Quality', palette='viridis')
plt.title('Hubungan Luas Rumah vs Harga')
plt.xlabel('Square Footage')
plt.ylabel('House Price')
plt.tight_layout()
plt.savefig(base_dir / '1_eda_distribution.png', dpi=200)
plt.close()

# Korelasi antar fitur numerik
corr = df.corr(numeric_only=True)
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Heatmap Korelasi Fitur')
plt.tight_layout()
plt.savefig(base_dir / '2_correlation_heatmap.png', dpi=200)
plt.close()

# =====================================================================
# 3. MACHINE LEARNING: REGRESSION MODEL
# =====================================================================
print("[*] Melatih model regresi harga rumah...")
feature_columns = ['Square_Footage', 'Num_Bedrooms', 'Num_Bathrooms', 'Year_Built', 'Lot_Size', 'Garage_Size', 'Neighborhood_Quality']
X = df[feature_columns]
y = df['House_Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print('\n[+] --- EVALUASI MODEL REGRESI ---')
print(f'MAE  : {mae:,.2f}')
print(f'RMSE : {rmse:,.2f}')
print(f'R2   : {r2:.4f}')

# Plot prediksi vs aktual
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=y_pred, color='darkgreen')
plt.plot([y.min(), y.max()], [y.min(), y.max()], linestyle='--', color='red', linewidth=1)
plt.title('Prediksi vs Harga Aktual')
plt.xlabel('Harga Aktual')
plt.ylabel('Harga Prediksi')
plt.tight_layout()
plt.savefig(base_dir / '3_regression_prediction.png', dpi=200)
plt.close()

print("\n[!] Seluruh analisis selesai! Grafik disimpan dalam format PNG.")
