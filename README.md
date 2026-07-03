# 🫘 Dry Bean Classification — Class Imbalance & Macro F1

Machine learning project analyzing the impact of **class imbalance** on multiclass classification, using the [Dry Bean Dataset](https://www.kaggle.com/datasets/muratkokludataset/dry-bean-dataset) from Kaggle. The goal is to classify bean varieties from their geometric features while mitigating imbalance and optimizing the **Macro F1-score**.

## 📂 Repository Contents

| File | Description |
|------|-------------|
| `project_proporsal.ipynb` | Exploratory data analysis: feature inspection, class distribution, and imbalance diagnosis |
| `project_imbalance.ipynb` | Full pipeline: preprocessing, imbalance mitigation, ensemble modeling, and evaluation |
| `project_summary.md` | Summary of methodology, key results, and conclusions |

## 📊 Dataset

- **16 numerical features** describing geometric properties of beans (Area, Perimeter, etc.)
- **7 bean varieties** as target classes
- Heavily imbalanced: the majority class (DERMASON) has ~3,500 instances, while the minority class (BOMBAY) has only ~500

## ⚙️ Methodology

1. **Preprocessing** — duplicate removal, label encoding, stratified train-test split, outlier analysis, and feature scaling
2. **Imbalance mitigation** — oversampling (`RandomOverSampler`, `SMOTEENN`), undersampling, and class weight adjustment with `imbalanced-learn`
3. **Ensemble modeling** with hyperparameter tuning via `Optuna`:
   - Random Forest
   - LightGBM
   - AdaBoost
   - Voting Classifier (soft & hard voting)
   - Stacking Classifier (RF + LGBM + AdaBoost)
4. **Evaluation** — stratified cross-validation, hold-out test set, classification reports, and confusion matrix analysis, prioritizing **Macro F1** over accuracy

## 🏆 Key Findings

- Accuracy is misleading on imbalanced data; **Macro F1** gives a fairer picture of per-class performance
- Without balancing, minority classes suffer from low recall
- The best results come from **combining class weight adjustment with oversampling**, improving minority-class recall with only a slight precision trade-off

## 🛠️ Tech Stack

`Python` · `scikit-learn` · `LightGBM` · `imbalanced-learn` · `Optuna` · `pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `kagglehub`

## 🚀 Getting Started

```bash
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm imbalanced-learn optuna kagglehub
```

Open the notebooks in Jupyter or Google Colab and run the cells in order. The dataset is downloaded automatically via `kagglehub`.

## 🔮 Future Work

- Test additional ensemble architectures
- Deeper hyperparameter tuning
- Validate the approach on other imbalanced datasets
