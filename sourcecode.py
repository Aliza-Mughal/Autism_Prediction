# ==============================
# AUTISM PREDICTION USING ML
# Self-Describing Visualizations
# ==============================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn import metrics
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import ConfusionMatrixDisplay

import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8')

# ------------------------------
# Load Dataset
# ------------------------------
df = pd.read_csv("train.csv")
print(df.head())
print(df.shape)
df.info()
df.describe().T

# ------------------------------
# Initial Exploration
# ------------------------------
print(df['ethnicity'].value_counts())
print(df['relation'].value_counts())

# ------------------------------
# Data Cleaning
# ------------------------------
df = df.replace({'yes':1, 'no':0, '?':'Others', 'others':'Others'})

# ------------------------------
# Target Distribution
# ------------------------------
plt.figure(figsize=(6,6))
plt.pie(
    df['Class/ASD'].value_counts().values,
    labels=['Non-Autistic', 'Autistic'],
    autopct='%1.1f%%',
    startangle=90,
    colors=['#66c2a5', '#fc8d62']
)
plt.title(
    "Class Distribution of Autism Spectrum Disorder\n"
    "Shows imbalance between autistic and non-autistic samples",
    fontsize=12
)
plt.show()

# ------------------------------
# Separate Column Types
# ------------------------------
ints, floats, objects = [], [], []

for col in df.columns:
    if np.issubdtype(df[col].dtype, np.integer):
        ints.append(col)
    elif np.issubdtype(df[col].dtype, np.floating):
        floats.append(col)
    else:
        objects.append(col)

for col in ['ID', 'Class/ASD']:
    if col in ints:
        ints.remove(col)

# ------------------------------
# Integer Feature Distributions
# ------------------------------
df_melted = df.melt(
    id_vars=['ID', 'Class/ASD'],
    value_vars=ints,
    var_name='Question',
    value_name='Response'
)

plt.figure(figsize=(15,15))
for i, col in enumerate(ints):
    plt.subplot(5,3,i+1)
    sb.countplot(
        x='Response',
        hue='Class/ASD',
        data=df_melted[df_melted['Question'] == col],
        palette='Set2'
    )
    plt.title(
        f"{col} Screening Question\n"
        "Comparison between ASD and Non-ASD responses",
        fontsize=8
    )
    plt.xlabel("")
    plt.ylabel("Number of Individuals")
    plt.legend(title="ASD Class")
plt.tight_layout()
plt.show()

# ------------------------------
# Categorical Feature Distributions
# ------------------------------
plt.figure(figsize=(12,12))
for i, col in enumerate(objects):
    plt.subplot(5,1,i+1)
    sb.countplot(
        x=col,
        hue='Class/ASD',
        data=df,
        palette='pastel'
    )
    plt.title(
        f"Distribution of {col}\n"
        "Autistic vs Non-Autistic Comparison",
        fontsize=9
    )
    plt.xlabel("")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ------------------------------
# Country-wise Distribution
# ------------------------------
plt.figure(figsize=(12,4))
sb.countplot(
    data=df,
    x='contry_of_res',
    hue='Class/ASD',
    palette='husl'
)
plt.title(
    "Country-wise Autism Distribution\n"
    "Shows geographical imbalance in the dataset",
    fontsize=12
)
plt.xlabel("Country of Residence")
plt.ylabel("Number of Individuals")
plt.xticks(rotation=90)
plt.legend(title="ASD Class")
plt.show()

# ------------------------------
# Float Feature Distributions
# ------------------------------
plt.figure(figsize=(15,5))
for i, col in enumerate(floats):
    plt.subplot(1,2,i+1)
    sb.histplot(df[col], kde=True, color='purple')
    plt.title(
        f"Distribution of {col}\n"
        "Shows skewness and spread of the feature",
        fontsize=11
    )
    plt.xlabel(col)
    plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# ------------------------------
# Boxplots for Outliers
# ------------------------------
plt.figure(figsize=(15,5))
for i, col in enumerate(floats):
    plt.subplot(1,2,i+1)
    sb.boxplot(x=df[col], color='skyblue')
    plt.title(
        f"Outlier Detection in {col}\n"
        "Highlights extreme values",
        fontsize=11
    )
    plt.xlabel(col)
plt.tight_layout()
plt.show()

# ------------------------------
# Remove Extreme Outliers
# ------------------------------
df = df[df['result'] > -5]

# ------------------------------
# Age Group Feature
# ------------------------------
def convertAge(age):
    if age < 4:
        return 'Toddler'
    elif age < 12:
        return 'Kid'
    elif age < 18:
        return 'Teenager'
    elif age < 40:
        return 'Young'
    else:
        return 'Senior'

df['ageGroup'] = df['age'].apply(convertAge)

plt.figure(figsize=(8,5))
sb.countplot(
    x='ageGroup',
    hue='Class/ASD',
    data=df,
    palette='coolwarm'
)
plt.title(
    "Age Group vs Autism\n"
    "Shows ASD prevalence across age categories",
    fontsize=12
)
plt.xlabel("Age Group")
plt.ylabel("Number of Individuals")
plt.legend(title="ASD Class")
plt.show()

# ------------------------------
# Composite Features
# ------------------------------
def add_feature(data):
    data['sum_score'] = 0
    for col in data.loc[:,'A1_Score':'A10_Score'].columns:
        data['sum_score'] += data[col]
    data['ind'] = data['austim'] + data['used_app_before'] + data['jaundice']
    return data

df = add_feature(df)

plt.figure(figsize=(10,5))
sb.countplot(
    x='sum_score',
    hue='Class/ASD',
    data=df,
    palette='viridis'
)
plt.title(
    "Total Screening Score vs Autism\n"
    "Higher scores indicate higher likelihood of autism",
    fontsize=12
)
plt.xlabel("Total Screening Score (A1–A10)")
plt.ylabel("Number of Individuals")
plt.legend(title="ASD Class")
plt.show()

# ------------------------------
# Log Transformation
# ------------------------------
df['age'] = df['age'].apply(lambda x: np.log(x))

plt.figure(figsize=(6,4))
sb.histplot(df['age'], kde=True, color='green')
plt.title(
    "Log-Transformed Age Distribution\n"
    "Used to reduce skewness",
    fontsize=11
)
plt.xlabel("Log(Age)")
plt.ylabel("Frequency")
plt.show()

# ------------------------------
# Label Encoding
# ------------------------------
def encode_labels(data):
    for col in data.columns:
        if data[col].dtype == 'object':
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col])
    return data

df = encode_labels(df)

# ------------------------------
# Correlation Heatmap
# ------------------------------
plt.figure(figsize=(12,10))
sb.heatmap(
    df.corr() > 0.8,
    annot=True,
    cmap='coolwarm',
    cbar=False
)
plt.title(
    "Highly Correlated Features Heatmap\n"
    "Identifies redundant features",
    fontsize=13
)
plt.show()

# ------------------------------
# Feature Selection
# ------------------------------
removal = ['ID', 'age_desc', 'used_app_before', 'austim']
features = df.drop(removal + ['Class/ASD'], axis=1)
target = df['Class/ASD']

# ------------------------------
# Train-Test Split & Oversampling
# ------------------------------
X_train, X_val, Y_train, Y_val = train_test_split(
    features, target, test_size=0.2, random_state=10
)

ros = RandomOverSampler(sampling_strategy='minority', random_state=0)
X, Y = ros.fit_resample(X_train, Y_train)

# ------------------------------
# Scaling
# ------------------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_val = scaler.transform(X_val)

# ------------------------------
# Model Training & Evaluation
# ------------------------------
models = [
    LogisticRegression(),
    XGBClassifier(),
    SVC(kernel='rbf')
]

for model in models:
    model.fit(X, Y)
    print(model.__class__.__name__)
    print("Training AUC :", metrics.roc_auc_score(Y, model.predict(X)))
    print("Validation AUC :", metrics.roc_auc_score(Y_val, model.predict(X_val)))
    print("-"*40)

# ------------------------------
# Confusion Matrix
# ------------------------------
ConfusionMatrixDisplay.from_estimator(
    models[0],
    X_val,
    Y_val,
    display_labels=['Non-Autistic', 'Autistic'],
    cmap='Blues'
)
plt.title(
    "Confusion Matrix – Logistic Regression\n"
    "Classification performance on validation data",
    fontsize=12
)
plt.show()
