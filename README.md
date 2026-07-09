# Decision-Tree-Regression-with-Hyperparameter-Tuning

# Human Resources Analytics: Salary Verification & Fraud Detection using Decision Tree Regression

This repository contains an end-to-end Machine Learning workflow demonstrating how to apply **Decision Tree Regression** paired with rigorous hyperparameter tuning methods (`GridSearchCV` and `RandomizedSearchCV`) to detect discrepancies in salary negotiations.

---

## 📊 Business Problem

### Background
During corporate recruitment and executive hiring processes, prospective candidates frequently declare their previous job titles and corresponding salary packages (e.g., *"I was an Regional Manager earning $165k/year"*). 

Human Resource (HR) departments must quickly ascertain if these claims are structurally aligned with standard market rates or if the candidate is exaggerating their compensation history to artificially inflate their new job offer.

### The Problem
* **The "Truth or Bluff" Dilemma:** Manually auditing past salary data is slow, subject to bias, and relies heavily on static salary bands that do not account for non-linear progressions between corporate hierarchy levels.
* **The Objective:** Build a predictive model that maps a candidate's verified **Position Level** to an expected **Salary**. When a new candidate applies (e.g., at an intermediate position level of **6.5**), the model must precisely infer the baseline market compensation to flag anomalies.

---

## 🛠️ Technical Solution

To capture the non-linear, step-wise structure of hierarchical corporate compensation, we implemented a **Decision Tree Regressor**. 

Because baseline Decision Trees are highly prone to variance and overfitting, the technical framework incorporates robust hyperparameter tuning mechanisms to find the most generalized predictive boundaries.

### Project Architecture & Workflow
1. **Data Ingestion:** Imports structural positioning data mapping 10 discrete corporate seniority levels to their respective baseline salaries.
2. **Base Modeling:** Trains a default `DecisionTreeRegressor` as a baseline benchmark.
3. **Hyperparameter Optimization:** 
   * **`GridSearchCV`:** Conducts an exhaustive search across 360 parameter combinations using 5-fold cross-validation.
   * **`RandomizedSearchCV`:** Executes a randomized search over 100 iterations to optimize efficiency across continuous/discrete probability distributions.
4. **Performance Evaluation:** Evaluates and compares models utilizing Cross-Validation **Mean Squared Error (MSE)** and handles prediction inference for a 6.5 position level.

---

## 📦 Hyperparameter Search Space

| Model Workflow | Hyperparameter Strategy | Best Parameters Found | 5-Fold CV MSE | Predicted Salary (Level 6.5) |
| :--- | :--- | :--- | :--- | :--- |
| **Base Model** | None (Defaults) | *None* | N/A | **$150,000.00** |
| **GridSearchCV** | Exhaustive Search | `criterion: squared_error`<br>`max_depth: None`<br>`min_samples_leaf: 1`<br>`min_samples_split: 2`<br>`splitter: random` | **56,692,500,000.0** | **$200,000.00** |
| **RandomizedSearchCV** | Stochastic Sampling | `criterion: friedman_mse`<br>`max_depth: 15`<br>`min_samples_leaf: 1`<br>`min_samples_split: 3`<br>`splitter: best` | 83,788,125,000.0 | **$130,000.00** |


<img width="567" height="470" alt="image" src="https://github.com/user-attachments/assets/2bb735ef-843b-4083-9693-dc9318978bfc" />
<img width="578" height="470" alt="image" src="https://github.com/user-attachments/assets/1c6bf521-10e1-430f-907f-d82148f6ce34" />
<img width="612" height="470" alt="image" src="https://github.com/user-attachments/assets/55332259-de2a-474e-8bc8-bc4d865d4c30" />

