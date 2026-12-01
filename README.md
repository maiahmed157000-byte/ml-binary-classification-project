# Binary Classification Comparative Study

## Team Information
- **Course:** AIN3101 - Machine Learning (Fall 2026)
- **University:** Badr University in Assiut
- **Team Members:**
  - Mai Ahmed 
  - Malak Mohammed 
  - Myriam George 

## Project Overview
This project implements an end-to-end, leak-free binary classification workflow on two real-world tabular datasets from the UCI Machine Learning Repository. For each dataset, data cleaning, missing-value imputation, categorical encoding (`OneHotEncoder`), feature scaling (`StandardScaler`), and stratified/official train-test splitting are encapsulated in `scikit-learn` pipelines. Three distinct model families (**Logistic Regression**, **Random Forest**, and **MLP Classifier**) are tuned using `GridSearchCV` (optimizing $F_1$-score) and evaluated fairly on held-out test sets.

## Datasets, Sources & Licenses
1. **Adult Census Income Dataset**
   - **Source & Link:** [UCI Machine Learning Repository — Adult (ID: 2)](https://archive.ics.uci.edu/dataset/2/adult)
   - **License:** CC BY 4.0
   - **Task:** Predict whether annual income exceeds `$50K` (`<=50K` vs. `>50K`) across `32,561` training and `16,281` test instances (`105` features after preprocessing).
2. **Bank Marketing Dataset (`bank-additional-full.csv`)**
   - **Source & Link:** [UCI Machine Learning Repository — Bank Marketing (ID: 222)](https://archive.ics.uci.edu/dataset/222/bank+marketing)
   - **License:** CC BY 4.0
   - **Task:** Predict term deposit subscription (`no` vs. `yes`) across `41,188` records (`80/20` stratified split, `56` features after preprocessing). The `duration` column is dropped prior to modeling to prevent data leakage.

## Repository / Folder Structure
- `project.ipynb`: Complete Jupyter Notebook containing data preprocessing, hyperparameter tuning, evaluation metrics, comparison tables, and visualizations.
- `data/`: Raw dataset files (`adult.data`, `adult.test`, `bank-additional-full.csv`).
- `README.md`: Project summary, dataset links and licenses, results overview, and execution instructions.
- `AIN3101_Binary_Classification_Report_with_figures.pdf`: Detailed scientific report covering methodology, results, technical discussion, and limitations.

## Key Results Summary
- **Adult Dataset:** **Random Forest** achieved the best overall performance (`Accuracy = 0.8636`, `F1-Score = 0.6738`), outperforming MLP Classifier (`F1 = 0.6509`) and Logistic Regression (`F1 = 0.6501`).
- **Bank Marketing Dataset:** **Random Forest** achieved the highest `F1-Score` (`0.3947`) and `Recall` (`0.2899`) under class imbalance (`~11.27%` positive class), compared to Logistic Regression (`F1 = 0.3333`) and MLP Classifier (`F1 = 0.3292`).

## Requirements & How to Run
- **Python Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`
1. Open the `ml_project` folder in VS Code.
2. Select the `.venv` Python environment as the Jupyter kernel.
3. Open `project.ipynb`, click **Restart** then **Run All**, and press `Ctrl + S` to save.
