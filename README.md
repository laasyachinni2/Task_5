# Task 5: Decision Trees and Random Forests
**AI & ML Internship – ElevateLabs**

## Objective
Learn tree-based models for classification using the Heart Disease Dataset.

## Tools & Libraries
- Python 3, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn

## Dataset
Heart Disease Dataset (UCI-style, 303 samples, 13 features + 1 target).

| Feature | Description |
|---|---|
| age | Age of the patient |
| sex | Sex (0 = Female, 1 = Male) |
| cp | Chest pain type (0–3) |
| trestbps | Resting blood pressure (mm Hg) |
| chol | Serum cholesterol (mg/dl) |
| fbs | Fasting blood sugar > 120 mg/dl |
| restecg | Resting ECG results (0–2) |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression induced by exercise |
| slope | Slope of the peak exercise ST segment |
| ca | Number of major vessels (0–3) |
| thal | Thalassemia type |
| **target** | **1 = Heart Disease, 0 = No Disease** |

## Steps Performed

### 1. Decision Tree Classifier (No Depth Limit)
- Trained a full decision tree → **Train Acc: 100%, Test Acc: 75.4%**
- Demonstrates clear **overfitting** when no constraints are applied.

### 2. Overfitting Analysis & Depth Control
- Swept `max_depth` from 1 to 15
- Best depth found: **7** → **Test Acc: 81.97%**
- Controlled depth significantly reduces overfitting gap.

### 3. Random Forest (100 Trees)
- Ensemble of 100 decision trees with bagging
- **Train Acc: 100%, Test Acc: 83.61%**
- Outperforms single decision tree on test data.

### 4. Feature Importances
| Rank | Feature | Importance (RF) |
|---|---|---|
| 1 | thalach | 0.172 |
| 2 | oldpeak | 0.169 |
| 3 | trestbps | 0.154 |
| 4 | chol | 0.122 |
| 5 | age | 0.107 |

### 5. Cross-Validation (5-Fold)
| Model | Mean Accuracy | Std Dev |
|---|---|---|
| Decision Tree (depth=7) | 78.23% | ±3.59% |
| Random Forest | **84.51%** | ±7.80% |

## Output Plots
| File | Description |
|---|---|
| `decision_tree_visualization.png` | Visual tree diagram |
| `overfitting_analysis.png` | Train vs Test accuracy across depths |
| `feature_importances.png` | RF & DT feature importance bar charts |
| `accuracy_comparison.png` | Model comparison bar chart |
| `confusion_matrices.png` | Confusion matrix for both models |
| `cross_validation.png` | 5-fold CV scores per fold |

## Interview Questions & Answers

**1. How does a decision tree work?**  
It recursively splits data on the feature that best separates classes (measured by impurity like Gini or entropy), forming a tree of if/else rules until a stopping criterion is met.

**2. What is entropy and information gain?**  
Entropy measures the disorder/impurity in a node: H = -Σ p·log₂(p). Information Gain = parent entropy − weighted average of children's entropy. The feature with the highest IG is chosen for splitting.

**3. How is random forest better than a single tree?**  
RF trains many trees on different random subsets of data and features (bagging + feature randomness), then aggregates predictions. This reduces variance and overfitting, leading to better generalization.

**4. What is overfitting and how do you prevent it?**  
Overfitting is when a model learns noise in training data, performing well on training but poorly on unseen data. Prevention: limit `max_depth`, set `min_samples_split`, use pruning, or use ensemble methods like Random Forest.

**5. What is bagging?**  
Bootstrap Aggregating — train multiple models on different random samples (with replacement) of the training data, then average their predictions. Reduces variance without increasing bias.

**6. How do you visualize a decision tree?**  
Using `sklearn.tree.plot_tree()` or `export_graphviz()` with Graphviz. Each node shows the split condition, Gini/entropy, sample count, and class distribution.

**7. How do you interpret feature importance?**  
Feature importance in trees = total reduction in impurity (weighted by samples) contributed by each feature across all splits. Higher value = more influential feature for prediction.

**8. Pros/Cons of Random Forests?**  
✅ Pros: High accuracy, handles missing data, robust to outliers, no feature scaling needed, built-in feature importance.  
❌ Cons: Slow to train/predict with many trees, less interpretable than a single tree, high memory usage.

## How to Run
```bash
pip install scikit-learn pandas numpy matplotlib seaborn
python decision_tree_random_forest.py
```
