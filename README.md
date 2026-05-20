# End-to-End Multiclass Diabetes Risk Classification Pipeline

An advanced, production-ready machine learning pipeline engineered to predict patient diabetic status (**Healthy**, **Prediabetes**, or **Diabetes**) using complex multi-class classification techniques. This project processes a substantial health survey dataset of **253,680 records** and addresses a severe **1.83% minority class imbalance** by optimizing and evaluating six distinct algorithmic paradigms.

## 🚀 Key Project Milestones
*   **Data Architecture:** Cleanly ingested and processed over 250k data rows, engineered robust continuous scaling pipelines, and isolated high-dimensional risk factors.
*   **Imbalance Engineering:** Mitigated extreme class disparity (where Prediabetes accounts for a tiny 1.83% of data) using custom row-weighted configurations and loss function scale-tuning.
*   **Multi-Model Ecosystem:** Implemented, optimized, and cross-evaluated six architectural frameworks spanning linear math, probabilistic boundaries, and boosting ensembles.
*   **Model Serialization:** Frozen and serialized top-performing analytical engines and scaling states into production-ready `.pkl` formats for instant application integration.

---

## 📊 Evaluation & Visualization Dashboards

The complete structural performance breakdown across our model iterations, emphasizing the engineering trade-offs between optimizing for raw accuracy versus safety-critical clinical recall.

### 1. The Machine Learning Leaderboard
We evaluated six distinct model configurations side-by-side. While standard tree models optimized for raw accuracy by completely ignoring minority classes, our balanced configurations successfully prioritized patient recall.

![Model Comparison Leaderboard](diabetes_model_comparison.png)

### 2. Confusion Matrix Heatmaps
This side-by-side comparison visualizes how forcing balanced class weights dynamically shifts predictions into the correct diagnostic categories for rare classes like Prediabetes, eliminating the "accuracy illusion" of standard metrics.

![XGBoost Error Comparison](xgb_model_error_comparison.png)

### 3. Multi-Class ROC-AUC Curves
The Area Under the Curve (AUC) demonstrates our balanced ensemble's true mathematical capability to distinctly separate healthy individuals from prediabetic and diabetic cases across every possible decision threshold.

![ROC-AUC Curves](xgb_multiclass_roc_curves.png)

### 4. Global Feature Importance
The definitive clinical risk metrics (`BMI`, `GenHlth`, `Age`, `HighBP`) that drove the highest predictive weight within our final optimized XGBoost architecture.

![Feature Importances](xgb_feature_importances.png)

---

## 🏆 Final Model Performance Matrix

| Model / Framework | Overall Accuracy | Prediabetes (1) Recall | Diabetes (2) Recall | Best Architectural Use-Case |
| :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression (Balanced)** | 64.58% | **33.00%** | 58.00% | **Early Screening Winner:** Maximum catch rate for the rarest prediabetes cases. |
| **Random Forest (Balanced)** | 70.93% | 9.00% | **70.00%** | **Clinical Diagnostic Winner:** Exceptional performance for full diabetes detection. |
| **Standard XGBoost** | **84.95%** | 0.00% | 18.00% | **Flawed Metric Optimization:** High baseline score achieved by safely ignoring minority classes. |
| **Balanced XGBoost** | 62.70% | 31.00% | 62.00% | **Robust Ensemble Baseline:** Solid balanced performance after direct weight adjustments. |
| **Gaussian Naive Bayes** | 75.79% | 2.00% | 57.00% | **Instant Statistical Check:** Lightning fast, but assumes features don't interact. |
| **Single Decision Tree (Balanced)** | 58.84% | 27.00% | 64.00% | **Total Interpretability:** Clear rule pathways, performing surprisingly well for a small single tree. |

---

## 🛠️ Pipeline Architecture & Project Structure

The codebase is organized chronologically across operational notebook sections to maintain a clear data provenance trail:
*   **Sections 1–4: Data Engineering Foundation** — CSV ingestion, EDA exploratory analysis of class skews, stratified train-test splitting, and `StandardScaler` feature scaling.
*   **Section 5: Baseline Optimization** — Establishing our baseline `LogisticRegression` configuration using cost-sensitive balanced class weights.
*   **Sections 6–7: Interpretability & Interactivity** — Compiling global feature rankings and building an interactive custom patient risk screening console script.
*   **Sections 8–10: Ensemble Scaling** — Scaling up to complex tree-based ensembles with `RandomForestClassifier` and hyper-tuned `XGBClassifier` models.
*   **Sections 11–13: Alternative Boundary Metrics** — Investigating data limits using statistical `GaussianNB` and a transparent `DecisionTreeClassifier` capped at `max_depth=5`.
*   **Sections 14–17: Analytical Dashboard Generation** — Programmatically scripting and rendering our four primary performance visualization figures via `matplotlib` and `seaborn`.
*   **Section 18: Production Asset Serialization** — Freezing and exporting deployment-ready model weights and scaling parameters using `joblib`.

---

## 📦 Production Deployment Assets
Your repository's `saved_models/` directory contains frozen, serialized, and compressed assets ready for direct deployment within external inference environments or web frameworks (such as FastAPI or Flask):

*   `saved_models/scaler.pkl`: The exact geometric state scaling parameters calculated from the training data.
*   `saved_models/random_forest_balanced.pkl`: The high-performing clinical diagnostic model.
*   `saved_models/xgb_balanced.pkl`: The highly optimized balanced gradient boosting ensemble.

> ⚠️ **Inference Rule:** When pushing new, live patient data through these exported models for predictions, the raw inputs **must** be processed using `scaler.pkl` first to align feature dimensions correctly before sending them to the model array.
