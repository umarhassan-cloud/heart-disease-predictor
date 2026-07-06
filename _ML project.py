#!/usr/bin/env python
# coding: utf-8

# In[13]:


# Heart Disease Classification Project
# Date: January 2026
# Dataset: UCI Heart Disease - Cleveland Clinic

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             confusion_matrix, roc_auc_score, roc_curve,
                             classification_report)
import warnings
import time
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Set plotting style
plt.style.use('default')
sns.set_palette("husl")

print("=" * 80)
print("HEART DISEASE CLASSIFICATION PROJECT")
print("=" * 80)

# ==================== PHASE I: DATA LOADING & EDA ====================

# Load the dataset
df = pd.read_csv('heart_disease.csv')

print("\n" + "=" * 80)
print("PHASE I: EXPLORATORY DATA ANALYSIS")
print("=" * 80)

# Basic dataset information
print("\n1. Dataset Shape:")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n2. First Few Rows:")
print(df.head())

print("\n3. Dataset Info:")
print(df.info())

# Missing Value Analysis
print("\n4. Missing Value Analysis:")
# Replace '?' with NaN if present
df.replace('?', np.nan, inplace=True)

# Convert columns to appropriate types
for col in ['ca', 'thal']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

missing_values = df.isnull().sum()
print("Missing values per column:")
print(missing_values[missing_values > 0])

# Handle missing values - using median for numerical, mode for categorical
numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']
categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']

for col in numerical_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)

for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)

print("\nMissing values after handling:", df.isnull().sum().sum())

# Convert target to binary (0 = no disease, 1+ = disease)
print("\n5. Converting Target to Binary Classification:")
print("Original target distribution:")
print(df['num'].value_counts().sort_index())

df['num'] = df['num'].apply(lambda x: 0 if x == 0 else 1)

print("\nBinary target distribution:")
print(df['num'].value_counts())
print(f"Class Balance: No Disease = {(df['num']==0).sum()/len(df)*100:.2f}%, Disease = {(df['num']==1).sum()/len(df)*100:.2f}%")

# Statistical Summary
print("\n6. Statistical Summary of Numerical Features:")
print(df[numerical_cols].describe().round(2))

# Visualizations

fig = plt.figure(figsize=(16, 12))
# Subplot 1: Target Distribution
plt.subplot(3, 3, 2)
target_counts = df['num'].value_counts().sort_index()
colors = ['#2ecc71', '#e74c3c']
bars = plt.bar(['No Disease (0)', 'Disease (1)'], target_counts.values, color=colors, edgecolor='black', linewidth=1.5)
plt.title('Target Variable Distribution', fontsize=12, fontweight='bold')
plt.ylabel('Count', fontsize=10)
for i, (bar, v) in enumerate(zip(bars, target_counts.values)):
    plt.text(bar.get_x() + bar.get_width()/2, v + 3, str(v), 
             ha='center', va='bottom', fontweight='bold')

# Subplot 2: Age Distribution
plt.subplot(3, 3, 3)
plt.hist(df['age'], bins=20, color='#3498db', edgecolor='black', alpha=0.7)
plt.xlabel('Age (years)', fontsize=10)
plt.ylabel('Frequency', fontsize=10)
plt.title('Age Distribution', fontsize=12, fontweight='bold')
plt.axvline(df['age'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["age"].mean():.1f}')
plt.legend()

# Subplot 3: Cholesterol Distribution
plt.subplot(3, 3, 4)
plt.hist(df['chol'], bins=20, color='#e67e22', edgecolor='black', alpha=0.7)
plt.xlabel('Cholesterol (mg/dl)', fontsize=10)
plt.ylabel('Frequency', fontsize=10)
plt.title('Cholesterol Distribution', fontsize=12, fontweight='bold')
plt.axvline(df['chol'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["chol"].mean():.1f}')
plt.legend()

# Subplot 4: Age vs Heart Disease
plt.subplot(3, 3, 5)
df.boxplot(column='age', by='num', ax=plt.gca(), patch_artist=True)
plt.title('Age Distribution by Heart Disease', fontsize=12, fontweight='bold')
plt.suptitle('')
plt.xlabel('Heart Disease (0=No, 1=Yes)', fontsize=10)
plt.ylabel('Age', fontsize=10)

# Subplot 5: Max Heart Rate vs Heart Disease
plt.subplot(3, 3, 6)
df.boxplot(column='thalach', by='num', ax=plt.gca(), patch_artist=True)
plt.title('Max Heart Rate by Heart Disease', fontsize=12, fontweight='bold')
plt.suptitle('')
plt.xlabel('Heart Disease (0=No, 1=Yes)', fontsize=10)
plt.ylabel('Max Heart Rate', fontsize=10)

# Subplot 6: Gender Distribution
plt.subplot(3, 3, 7)
gender_disease = pd.crosstab(df['sex'], df['num'])
gender_disease.plot(kind='bar', ax=plt.gca(), color=colors, edgecolor='black')
plt.title('Gender vs Heart Disease', fontsize=12, fontweight='bold')
plt.xlabel('Gender (0=Female, 1=Male)', fontsize=10)
plt.ylabel('Count', fontsize=10)
plt.legend(['No Disease', 'Disease'])
plt.xticks(rotation=0)

# Subplot 7: Chest Pain Type Distribution
plt.subplot(3, 3, 8)
cp_counts = df['cp'].value_counts().sort_index()
plt.bar(cp_counts.index, cp_counts.values, color='#9b59b6', edgecolor='black')
plt.title('Chest Pain Type Distribution', fontsize=12, fontweight='bold')
plt.xlabel('Chest Pain Type', fontsize=10)
plt.ylabel('Count', fontsize=10)

# Subplot 9: Oldpeak Distribution
plt.subplot(3, 3, 9)
plt.hist(df['oldpeak'], bins=20, color='#1abc9c', edgecolor='black', alpha=0.7)
plt.xlabel('ST Depression (Oldpeak)', fontsize=10)
plt.ylabel('Frequency', fontsize=10)
plt.title('Oldpeak Distribution', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('eda_visualizations.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nEDA visualizations saved as 'eda_visualizations.png'")

# ==================== PHASE II: DATA PREPROCESSING ====================

print("\n" + "=" * 80)
print("PHASE II: DATA PREPROCESSING")
print("=" * 80)

# Separate features and target
X = df.drop('num', axis=1)
y = df['num']

print(f"\nFeature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")

# Create preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_cols)
    ])

# Fit and transform the data
X_preprocessed = preprocessor.fit_transform(X)

# Get feature names after preprocessing
onehot_features = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_cols)
feature_names = numerical_cols + list(onehot_features)

print(f"\nOriginal features: {X.shape[1]}")
print(f"After preprocessing: {X_preprocessed.shape[1]}")
print(f"Feature names after encoding: {len(feature_names)}")

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_preprocessed, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

print(f"\nTrain set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")
print(f"Train set class distribution: No Disease={sum(y_train==0)}, Disease={sum(y_train==1)}")
print(f"Test set class distribution: No Disease={sum(y_test==0)}, Disease={sum(y_test==1)}")

# Apply PCA
print("\n" + "-" * 80)
print("Applying PCA for Dimensionality Reduction")
print("-" * 80)

pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print(f"Original features: {X_train.shape[1]}")
print(f"PCA components to retain 95% variance: {pca.n_components_}")
print(f"Explained variance ratio: {sum(pca.explained_variance_ratio_):.4f}")
print(f"Reduced feature space: {X_train_pca.shape[1]} components")

# ==================== PHASE III: MODEL IMPLEMENTATION ====================

print("\n" + "=" * 80)
print("PHASE III: MODEL TRAINING & EVALUATION")
print("=" * 80)

# Dictionary to store results
results = {}

# Function to evaluate model
def evaluate_model(name, model, X_train, X_test, y_train, y_test, use_pca=False):
    """
    Train and evaluate a machine learning model
    """
    print(f"\n{'=' * 70}")
    print(f"Training: {name}")
    print('=' * 70)
    
    # Training
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Additional metrics
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
    ppv = precision  # Positive Predictive Value = Precision
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
    
    # ROC-AUC
    roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
    
    # Store results
    results[name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'ppv': ppv,
        'npv': npv,
        'specificity': specificity,
        'fpr': fpr,
        'training_time': training_time,
        'confusion_matrix': cm,
        'roc_auc': roc_auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'use_pca': use_pca
    }
    
    # Print results
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision (PPV): {precision:.4f}")
    print(f"Recall (TPR/Sensitivity): {recall:.4f}")
    print(f"Specificity (TNR): {specificity:.4f}")
    print(f"NPV: {npv:.4f}")
    print(f"False Positive Rate: {fpr:.4f}")
    if roc_auc:
        print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Training Time: {training_time:.4f} seconds")
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              No    Disease")
    print(f"Actual No     {tn:3d}    {fp:3d}")
    print(f"       Yes    {fn:3d}    {tp:3d}")
    
    return model

# 1. Logistic Regression (Baseline)
print("\n" + "=" * 80)
print("MODELS WITHOUT PCA")
print("=" * 80)

lr_model = evaluate_model(
    "Logistic Regression",
    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    X_train, X_test, y_train, y_test
)

# 2. K-Nearest Neighbors
knn_model = evaluate_model(
    "K-Nearest Neighbors (k=5)",
    KNeighborsClassifier(n_neighbors=5),
    X_train, X_test, y_train, y_test
)

# 3. Support Vector Machine
svm_model = evaluate_model(
    "Support Vector Machine (RBF)",
    SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE),
    X_train, X_test, y_train, y_test
)

# 4. Decision Tree
dt_model = evaluate_model(
    "Decision Tree (max_depth=5)",
    DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
    X_train, X_test, y_train, y_test
)

# 5. Random Forest
rf_model = evaluate_model(
    "Random Forest (100 trees)",
    RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    X_train, X_test, y_train, y_test
)

# 6. Artificial Neural Network (Required)
ann_model = evaluate_model(
    "Artificial Neural Network",
    MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=RANDOM_STATE),
    X_train, X_test, y_train, y_test
)

# Models with PCA
print("\n" + "=" * 80)
print("MODELS WITH PCA (95% Variance)")
print("=" * 80)

lr_pca_model = evaluate_model(
    "Logistic Regression (PCA)",
    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    X_train_pca, X_test_pca, y_train, y_test,
    use_pca=True
)

knn_pca_model = evaluate_model(
    "KNN (PCA)",
    KNeighborsClassifier(n_neighbors=5),
    X_train_pca, X_test_pca, y_train, y_test,
    use_pca=True
)

# ==================== PHASE IV: COMPARISON & VISUALIZATION ====================

print("\n" + "=" * 80)
print("PHASE IV: MODEL COMPARISON & RESULTS")
print("=" * 80)

# Create comparison dataframe
comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[m]['accuracy'] for m in results.keys()],
    'Precision': [results[m]['precision'] for m in results.keys()],
    'Recall (TPR)': [results[m]['recall'] for m in results.keys()],
    'Specificity': [results[m]['specificity'] for m in results.keys()],
    'FPR': [results[m]['fpr'] for m in results.keys()],
    'NPV': [results[m]['npv'] for m in results.keys()],
    'ROC-AUC': [results[m]['roc_auc'] if results[m]['roc_auc'] else 0 for m in results.keys()],
    'Training Time (s)': [results[m]['training_time'] for m in results.keys()]
})

print("\n" + "=" * 80)
print("MODEL COMPARISON TABLE")
print("=" * 80)
print(comparison_df.to_string(index=False))

# Save to CSV
comparison_df.to_csv('model_comparison.csv', index=False)
print("\n✓ Comparison table saved as 'model_comparison.csv'")

# Visualization 1: Confusion Matrices
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.ravel()

model_list = list(results.items())[:6]
for idx, (model_name, model_results) in enumerate(model_list):
    cm = model_results['confusion_matrix']
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'],
                cbar_kws={'shrink': 0.8})
    
    # Add title with accuracy
    axes[idx].set_title(f'{model_name}\nAcc: {model_results["accuracy"]:.3f} | AUC: {model_results["roc_auc"]:.3f if model_results["roc_auc"] else 0:.3f}',
                       fontsize=11, fontweight='bold')
    axes[idx].set_ylabel('True Label', fontsize=9)
    axes[idx].set_xlabel('Predicted Label', fontsize=9)

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Confusion matrices saved as 'confusion_matrices.png'")

# Visualization 2: ROC Curves
plt.figure(figsize=(12, 8))
colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22', '#34495e']

for idx, (model_name, model_results) in enumerate(results.items()):
    if model_results['y_pred_proba'] is not None:
        fpr_curve, tpr_curve, _ = roc_curve(y_test, model_results['y_pred_proba'])
        plt.plot(fpr_curve, tpr_curve, label=f"{model_name} (AUC = {model_results['roc_auc']:.3f})",
                linewidth=2.5, color=colors[idx % len(colors)])

plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=2)
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=9)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ ROC curves saved as 'roc_curves.png'")

# Visualization 3: Performance Metrics Comparison
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

metrics = ['Accuracy', 'Precision', 'Recall (TPR)', 'ROC-AUC']
colors_bars = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

for idx, metric in enumerate(metrics):
    ax = axes[idx // 2, idx % 2]
    data = comparison_df.sort_values(by=metric, ascending=True)
    
    bars = ax.barh(data['Model'], data[metric], color=colors_bars[idx], edgecolor='black', linewidth=1.2)
    ax.set_xlabel(metric, fontsize=11, fontweight='bold')
    ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
    
    # Add value labels
    for i, (bar, v) in enumerate(zip(bars, data[metric])):
        ax.text(v + 0.01, bar.get_y() + bar.get_height()/2, f'{v:.3f}', 
               va='center', fontsize=9, fontweight='bold')
    
    ax.set_xlim([0, 1.1])
    ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('performance_metrics.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Performance metrics saved as 'performance_metrics.png'")

# Visualization 4: Training Time Comparison
plt.figure(figsize=(10, 6))
time_data = comparison_df.sort_values(by='Training Time (s)', ascending=True)
bars = plt.barh(time_data['Model'], time_data['Training Time (s)'], 
                color='#9b59b6', edgecolor='black', linewidth=1.2)
plt.xlabel('Training Time (seconds)', fontsize=11, fontweight='bold')
plt.title('Training Time Comparison', fontsize=13, fontweight='bold')
plt.grid(axis='x', alpha=0.3)

for bar, v in zip(bars, time_data['Training Time (s)']):
    plt.text(v + 0.001, bar.get_y() + bar.get_height()/2, f'{v:.4f}s', 
            va='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('training_time.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Training time comparison saved as 'training_time.png'")

# Final Summary
print("\n" + "=" * 80)
print("ANALYSIS COMPLETE - SUMMARY")
print("=" * 80)

print("\nGenerated Files:")
print("  1. eda_visualizations.png - Exploratory Data Analysis plots")
print("  2. confusion_matrices.png - Confusion matrices for all models")
print("  3. roc_curves.png - ROC curves comparison")
print("  4. performance_metrics.png - Performance metrics bar charts")
print("  5. training_time.png - Training time comparison")
print("  6. model_comparison.csv - Numerical results table")

# Best Model Recommendation
best_model_idx = comparison_df['ROC-AUC'].idxmax()
best_model = comparison_df.loc[best_model_idx, 'Model']
best_auc = comparison_df.loc[best_model_idx, 'ROC-AUC']
best_acc = comparison_df.loc[best_model_idx, 'Accuracy']

print("\n" + "=" * 80)
print("RECOMMENDED MODEL")
print("=" * 80)
print(f"Best Model: {best_model}")
print(f"ROC-AUC Score: {best_auc:.4f}")
print(f"Accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
print(f"Precision: {comparison_df.loc[best_model_idx, 'Precision']:.4f}")
print(f"Recall: {comparison_df.loc[best_model_idx, 'Recall (TPR)']:.4f}")

print("\n" + "=" * 80)
print("PROJECT EXECUTION COMPLETE!")
print("=" * 80)


# In[ ]:




