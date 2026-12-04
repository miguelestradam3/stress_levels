# Sleep Health & Lifestyle – Stress Level Prediction

## Project Overview

This project uses **Python, Pandas, Seaborn, Matplotlib, and Scikit-learn** to perform exploratory data analysis and build machine learning models capable of predicting an individual's stress level based on sleep health, lifestyle, demographic, and blood pressure information.

The primary objective is to investigate relationships between lifestyle characteristics and reported stress levels, identify the most influential predictive features, and evaluate different regression algorithms.

The project follows a complete machine learning workflow, from data cleaning and exploratory analysis to model optimization, final evaluation, and permutation feature importance.

### Project Objectives

- Explore relationships between sleep quality, sleep duration, physical activity, and stress.
- Identify patterns and correlations within lifestyle and demographic variables.
- Engineer meaningful features from existing dataset columns.
- Develop and compare multiple regression models.
- Optimize model performance using cross-validation and hyperparameter tuning.
- Evaluate predictive performance using MAE, RMSE, and R².
- Identify the most influential variables using permutation importance.

---

## Dataset

**File:** `Sleep_health_and_lifestyle_dataset.csv`

The dataset contains 374 observations and 10 original columns.

### Features

| Feature | Description |
|---|---|
| Person ID | Unique identifier for each individual |
| Gender | Individual's gender |
| Age | Individual's age |
| Occupation | Professional occupation |
| Sleep Duration | Average number of hours of sleep |
| Quality of Sleep | Self-reported sleep quality |
| Physical Activity Level | Daily physical activity level |
| Stress Level | Reported stress level |
| BMI Category | Body Mass Index category |
| Blood Pressure | Systolic and diastolic blood pressure |

### Target Variable

**`Stress Level`**

The project treats stress level as a numerical target and formulates the problem as a supervised regression task.

`Person ID` is excluded from the predictive features because it is an identifier rather than a meaningful explanatory variable.

---

## Technologies & Libraries

The project uses the following Python libraries:

- **Pandas:** Data manipulation and analysis.
- **NumPy:** Numerical computations.
- **Matplotlib:** Data visualization.
- **Seaborn:** Statistical visualization.
- **Scikit-learn:** Data preprocessing, machine learning, model evaluation, and feature importance.
- **Joblib:** Saving the trained machine learning pipeline.

---

## Project Workflow

### 1. Setup & Reproducibility

- Import the required libraries.
- Configure visualization styles.
- Establish a reproducible random seed (`RANDOM_STATE = 42`).
- Load and inspect the dataset.
- Review dataset dimensions, data types, and memory usage.

### 2. Data Engineering & Cleaning

The dataset undergoes several cleaning and preparation steps:

- Inspect missing values and duplicate records.
- Standardize categorical values and remove unnecessary whitespace.
- Convert numerical columns to appropriate data types.
- Inspect potentially impossible or out-of-range values.
- Separate blood pressure into two numerical features:
  - `Systolic BP`
  - `Diastolic BP`
- Engineer an additional feature:
  - `Pulse Pressure` = Systolic BP − Diastolic BP.
- Exclude identifiers and unnecessary original columns from modeling.

### 3. Exploratory Data Analysis (EDA)

The exploratory analysis investigates the distribution and relationships of the dataset variables.

Visualizations include:

- Stress level distribution.
- Numerical feature histograms.
- Boxplots for outlier inspection.
- Categorical feature distributions.
- Feature-versus-target relationships.
- Correlation heatmaps.
- Grouped comparisons of stress levels.

The purpose is to identify potentially relevant patterns, unusual observations, and relationships that may help explain the target variable.

### 4. Data Preprocessing

A leakage-safe preprocessing pipeline is implemented using Scikit-learn.

**Numerical features:**
- Median imputation.
- Standard scaling.

**Categorical features:**
- Most-frequent imputation.
- One-hot encoding.

**Feature selection:**
- `SelectPercentile`
- `f_regression`

A `ColumnTransformer` and `Pipeline` ensure that preprocessing operations are fitted exclusively on training data and within cross-validation folds.

The dataset is divided into:

- 80% training data.
- 20% testing data.

A stratified split based on discretized target values is used to improve the representation of stress levels in both partitions.

### 5. Machine Learning Models

Several regression algorithms are evaluated and compared.

| Model | Purpose |
|---|---|
| Dummy Regressor | Establish a baseline performance |
| Ridge Regression | Regularized linear regression |
| Random Forest Regressor | Nonlinear ensemble learning |
| Extra Trees Regressor | Randomized tree ensemble |

Five-fold cross-validation is used to compare candidate models.

The primary selection criterion is Mean Absolute Error (MAE).

### 6. Hyperparameter Optimization

The best-performing candidate is selected based on its cross-validation MAE.

`GridSearchCV` is then used to optimize its hyperparameters.

The search is performed exclusively on the training dataset to avoid test-set leakage.

### 7. Model Evaluation

The final tuned model is evaluated using the held-out test dataset.

The following metrics are reported:

**Mean Absolute Error (MAE)**

Measures the average absolute difference between actual and predicted stress levels.

**Root Mean Squared Error (RMSE)**

Penalizes larger prediction errors more heavily.

**R² Score**

Measures how much variation in the target variable is explained by the model relative to a mean-prediction baseline.

Additional diagnostic visualizations include:

- Actual vs. predicted values.
- Residuals vs. predicted values.
- Residual distribution.
- Analysis of observations with the largest prediction errors.

### 8. Permutation Feature Importance

Permutation importance is used to investigate the contribution of individual features to predictive performance.

The methodology measures how much the model's MAE increases when a feature is randomly shuffled.

Features that produce larger increases in MAE are more influential to the fitted model's predictions.

Importance is calculated using the held-out test dataset and includes repeated permutations to estimate variability.

---

## Initial Model Results

The initial execution of the notebook produced the following results:

| Metric | Result |
|---|---:|
| Test MAE | 0.158 |
| Test RMSE | 0.474 |
| Test R² | 0.929 |

**Best-performing candidate:** Tuned Extra Trees Regressor.

These values represent an initial holdout evaluation and should be verified by rerunning the notebook in the intended environment.

### Initial Feature Importance Findings

The initial permutation importance analysis identified the following leading features:

1. Quality of Sleep
2. Sleep Duration
3. Occupation
4. Gender
5. Diastolic Blood Pressure

`Quality of Sleep` was particularly influential in the initial model.

This suggests that reported sleep quality contains substantial predictive information about reported stress levels in this dataset.

However, feature importance measures predictive contribution, not causation.

---

## Important Considerations & Limitations

Although the initial model achieved strong evaluation results, several limitations must be considered.

**1. Dataset size**

The dataset contains only 374 observations. A larger and more diverse dataset would help evaluate whether the discovered relationships generalize to other populations.

**2. Correlated variables**

Sleep quality and stress level may represent overlapping self-reported characteristics. Their relationship could contribute substantially to the model's predictive performance.

**3. Prediction timing**

Some features may have been collected at the same time as the target variable. Consequently, this model estimates stress using available lifestyle information rather than necessarily predicting future stress.

**4. Feature importance**

Correlated features can share predictive information. Permutation importance should therefore be interpreted alongside correlation analysis and domain knowledge.

**5. Practical application**

This project is intended for educational and exploratory purposes. It is not a clinical diagnostic system and should not be used for medical or other high-stakes decisions.

---

## Installation & Execution

### Requirements

- Python 3.10 or newer
- Jupyter Notebook or JupyterLab

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd YOUR_PROJECT_DIRECTORY
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

### 4. Open Jupyter Notebook

```bash
jupyter notebook
```

### 5. Execute the notebook

Open:

`Sleep_Health_Stress_Level_Regression.ipynb`

Make sure the dataset is located in the same directory as the notebook:

`Sleep_health_and_lifestyle_dataset.csv`

Execute all cells sequentially to reproduce the analysis and train the models.

---

## Project Structure

```text
Sleep-Health-Stress-Prediction/
│
├── Sleep_Health_Stress_Level_Regression.ipynb
│
├── Sleep_health_and_lifestyle_dataset.csv
│
├── stress_level_regression_pipeline.joblib
│
└── README.md
```

The `.joblib` model artifact is generated by the optional final notebook cell.

---

## Future Improvements

Potential improvements for future iterations include:

- Train an alternative model without `Quality of Sleep` to investigate predictive performance using other lifestyle variables.
- Experiment with additional regression algorithms.
- Implement repeated cross-validation to obtain more robust performance estimates.
- Evaluate performance on an independent dataset.
- Investigate feature interactions and nonlinear relationships.
- Explore SHAP values for more detailed model explanations.
- Develop a simple application for interactive stress-level predictions.

---

## Conclusion

This project demonstrates an end-to-end regression workflow using Python and Scikit-learn.

It combines exploratory data analysis, feature engineering, leakage-safe preprocessing, model comparison, hyperparameter optimization, regression evaluation, and permutation feature importance.

Beyond predicting stress levels, the project provides an opportunity to investigate how sleep patterns, physical activity, demographic characteristics, and blood pressure relate to reported stress.

The results serve as an initial machine learning baseline and a foundation for further experimentation with predictive modeling and feature interpretation.

---

**Technologies:** Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Machine Learning · Regression · Permutation Importance