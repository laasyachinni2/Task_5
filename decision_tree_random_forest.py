"""
Task 5: Decision Trees and Random Forests
AI & ML Internship - ElevateLabs
Dataset: Heart Disease Dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────
df = pd.read_csv('heart.csv')

feature_names = ['age','sex','cp','trestbps','chol','fbs',
                 'restecg','thalach','exang','oldpeak','slope','ca','thal']
X = df[feature_names]
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("=" * 60)
print("TASK 5: DECISION TREES AND RANDOM FORESTS")
print("=" * 60)
print(f"\nDataset shape : {df.shape}")
print(f"Train samples : {X_train.shape[0]}")
print(f"Test samples  : {X_test.shape[0]}")
print(f"Class balance :\n{y.value_counts()}")

# ─────────────────────────────────────────
# 2. DECISION TREE – FULL (OVERFIT)
# ─────────────────────────────────────────
dt_full = DecisionTreeClassifier(random_state=42)
dt_full.fit(X_train, y_train)
train_acc_full = accuracy_score(y_train, dt_full.predict(X_train))
test_acc_full  = accuracy_score(y_test,  dt_full.predict(X_test))

print("\n--- Decision Tree (No Depth Limit) ---")
print(f"Train Accuracy : {train_acc_full:.4f}")
print(f"Test  Accuracy : {test_acc_full:.4f}")
print(f"Tree Depth     : {dt_full.get_depth()}")

# ─────────────────────────────────────────
# 3. OVERFITTING ANALYSIS – VARY MAX DEPTH
# ─────────────────────────────────────────
depths = range(1, 16)
train_accs, test_accs = [], []

for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt.fit(X_train, y_train)
    train_accs.append(accuracy_score(y_train, dt.predict(X_train)))
    test_accs.append(accuracy_score(y_test,  dt.predict(X_test)))

best_depth = depths[np.argmax(test_accs)]
print(f"\n--- Overfitting Analysis ---")
print(f"Best max_depth (test acc): {best_depth}")

# ─────────────────────────────────────────
# 4. DECISION TREE – BEST DEPTH
# ─────────────────────────────────────────
dt_best = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
dt_best.fit(X_train, y_train)
train_acc_best = accuracy_score(y_train, dt_best.predict(X_train))
test_acc_best  = accuracy_score(y_test,  dt_best.predict(X_test))

print(f"\n--- Decision Tree (max_depth={best_depth}) ---")
print(f"Train Accuracy : {train_acc_best:.4f}")
print(f"Test  Accuracy : {test_acc_best:.4f}")
print(f"\nClassification Report:\n")
print(classification_report(y_test, dt_best.predict(X_test),
                             target_names=['No Disease','Disease']))

# ─────────────────────────────────────────
# 5. RANDOM FOREST
# ─────────────────────────────────────────
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
train_acc_rf = accuracy_score(y_train, rf.predict(X_train))
test_acc_rf  = accuracy_score(y_test,  rf.predict(X_test))

print(f"\n--- Random Forest (100 trees) ---")
print(f"Train Accuracy : {train_acc_rf:.4f}")
print(f"Test  Accuracy : {test_acc_rf:.4f}")
print(f"\nClassification Report:\n")
print(classification_report(y_test, rf.predict(X_test),
                             target_names=['No Disease','Disease']))

# ─────────────────────────────────────────
# 6. CROSS-VALIDATION
# ─────────────────────────────────────────
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_dt = cross_val_score(dt_best, X, y, cv=kf, scoring='accuracy')
cv_rf = cross_val_score(rf,      X, y, cv=kf, scoring='accuracy')

print(f"\n--- 5-Fold Cross-Validation ---")
print(f"Decision Tree  : {cv_dt.mean():.4f} ± {cv_dt.std():.4f}")
print(f"Random Forest  : {cv_rf.mean():.4f} ± {cv_rf.std():.4f}")

# ─────────────────────────────────────────
# 7. FEATURE IMPORTANCES
# ─────────────────────────────────────────
fi_rf = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
fi_dt = pd.Series(dt_best.feature_importances_, index=feature_names).sort_values(ascending=False)

print(f"\n--- Feature Importances (Random Forest) ---")
print(fi_rf.to_string())

# ═══════════════════════════════════════════
#  PLOTTING
# ═══════════════════════════════════════════

# ── Plot 1: Visualize Decision Tree ────────
fig, ax = plt.subplots(figsize=(22, 10))
plot_tree(dt_best, feature_names=feature_names,
          class_names=['No Disease', 'Disease'],
          filled=True, rounded=True, fontsize=9, ax=ax)
ax.set_title(f'Decision Tree Visualization (max_depth={best_depth})',
             fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('decision_tree_visualization.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[Saved] decision_tree_visualization.png")

# ── Plot 2: Overfitting Analysis ────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(list(depths), train_accs, 'o-', label='Train Accuracy', color='#2196F3', lw=2)
ax.plot(list(depths), test_accs,  's-', label='Test  Accuracy', color='#FF5722', lw=2)
ax.axvline(best_depth, color='green', linestyle='--', alpha=0.7,
           label=f'Best depth = {best_depth}')
ax.set_xlabel('Max Depth', fontsize=13)
ax.set_ylabel('Accuracy', fontsize=13)
ax.set_title('Overfitting Analysis: Decision Tree Depth vs Accuracy', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('overfitting_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] overfitting_analysis.png")

# ── Plot 3: Feature Importances ─────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, fi, title, color in zip(
        axes,
        [fi_rf, fi_dt],
        ['Random Forest Feature Importances', 'Decision Tree Feature Importances'],
        ['#4CAF50', '#2196F3']):
    fi.plot(kind='barh', ax=ax, color=color, edgecolor='white')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Importance', fontsize=11)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('feature_importances.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] feature_importances.png")

# ── Plot 4: Accuracy Comparison Bar ─────────
fig, ax = plt.subplots(figsize=(9, 5))
models  = ['DT (Full)', f'DT (depth={best_depth})', 'Random Forest']
t_accs  = [train_acc_full, train_acc_best, train_acc_rf]
te_accs = [test_acc_full,  test_acc_best,  test_acc_rf]

x = np.arange(len(models))
w = 0.35
bars1 = ax.bar(x - w/2, t_accs,  w, label='Train', color='#42A5F5', edgecolor='white')
bars2 = ax.bar(x + w/2, te_accs, w, label='Test',  color='#EF5350', edgecolor='white')
ax.set_xticks(x); ax.set_xticklabels(models, fontsize=11)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_ylim(0, 1.1)
ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
for bar in bars1: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                           f'{bar.get_height():.2f}', ha='center', fontsize=9)
for bar in bars2: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                           f'{bar.get_height():.2f}', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig('accuracy_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] accuracy_comparison.png")

# ── Plot 5: Confusion Matrices ──────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, model, title in zip(
        axes,
        [dt_best, rf],
        [f'Decision Tree (depth={best_depth})', 'Random Forest']):
    cm = confusion_matrix(y_test, model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Disease','Disease'],
                yticklabels=['No Disease','Disease'])
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] confusion_matrices.png")

# ── Plot 6: Cross-Validation Scores ─────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(1,6), cv_dt, 'o-', label='Decision Tree', color='#2196F3', lw=2)
ax.plot(range(1,6), cv_rf, 's-', label='Random Forest', color='#4CAF50', lw=2)
ax.axhline(cv_dt.mean(), color='#2196F3', linestyle='--', alpha=0.5)
ax.axhline(cv_rf.mean(), color='#4CAF50', linestyle='--', alpha=0.5)
ax.set_xlabel('Fold', fontsize=12); ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('5-Fold Cross-Validation Scores', fontsize=14, fontweight='bold')
ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('cross_validation.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] cross_validation.png")

print("\n✅ All outputs generated successfully!")
