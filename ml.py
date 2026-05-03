import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report, 
                             confusion_matrix, roc_auc_score, roc_curve,
                             precision_score, recall_score, f1_score)
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv("bank_loan_data.csv")
print("First 10 rows:\n", df.head(10))
print("\nColumns:\n", df.columns)

df = df.dropna()

df = df.drop('Loan_ID', axis=1)

le_dict = {}
categorical_cols = ['Gender', 'Married', 'Dependents', 'Education', 
                    'Self_Employed', 'Property_Area']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})

print("\nAfter Encoding:\n", df.head())

X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

print("\nTarget Column: Loan_Status")
print("Features:", X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nTraining set size:", X_train_scaled.shape[0])
print("Testing set size:", X_test_scaled.shape[0])

svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', 
                class_weight='balanced', probability=True, random_state=42)
svm_model.fit(X_train_scaled, y_train)

print("\nModel trained successfully!")
print("Kernel:", svm_model.kernel)
print("C (Regularization):", svm_model.C)
print("Number of Support Vectors:", svm_model.n_support_.sum())

y_pred = svm_model.predict(X_test_scaled)
y_pred_proba = svm_model.predict_proba(X_test_scaled)[:, 1]

print("\n" + "="*50)
print("MODEL PERFORMANCE METRICS")
print("="*50)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)

print(f"\nAccuracy:  {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"AUC-ROC:   {auc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, 
      target_names=['Not Approved (0)', 'Approved (1)']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Approved', 'Approved'],
            yticklabels=['Not Approved', 'Approved'])
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC Curve (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
         label='Random Classifier')
plt.fill_between(fpr, tpr, alpha=0.2, color='darkorange')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve', fontsize=14, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

svm_linear = SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=42)
svm_linear.fit(X_train_scaled, y_train)
feature_importance = np.abs(svm_linear.coef_[0])
feature_names = X.columns

plt.figure(figsize=(10, 6))
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importance})
importance_df = importance_df.sort_values('Importance', ascending=True)
plt.barh(importance_df['Feature'], importance_df['Importance'], 
         color=plt.cm.viridis(np.linspace(0.2, 0.8, len(importance_df))))
plt.title('Feature Importance (Linear SVM)', fontsize=14, fontweight='bold')
plt.xlabel('Absolute Coefficient Value')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
x_pos = np.arange(len(y_test))
plt.scatter(x_pos[:50], y_test.iloc[:50], color='blue', alpha=0.6, 
            s=50, label='Actual', marker='o')
plt.scatter(x_pos[:50], y_pred[:50], color='red', alpha=0.6, 
            s=50, label='Predicted', marker='x')
plt.title('Actual vs Predicted (First 50 Samples)', fontsize=14, fontweight='bold')
plt.xlabel('Sample Index')
plt.ylabel('Loan Status (0=No, 1=Yes)')
plt.yticks([0, 1], ['Not Approved', 'Approved'])
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()