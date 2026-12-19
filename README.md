# Titanic Survival Analysis

Exploring which factors (sex, class, age, fare, port of embarkation) influenced
survival on the Titanic, using descriptive statistics, visualisation,
object-oriented programming, information theory and machine learning.

## Objective
Analyse Titanic passenger data, check results across NumPy, pandas and custom
classes, and test how model complexity and noisy labels affect overfitting.

## Skills demonstrated
- NumPy and pandas: cleaning, per-class median imputation, grouping
- Matplotlib: bar charts, histogram, scatter plot, subplots
- OOP: `Passenger` and `Manifest` classes
- Entropy, information gain and a decision tree built from scratch
- scikit-learn: decision tree, random forest, train/test evaluation
- Overfitting experiment: label flipping

## Data
Source: <add link to where you got the Titanic file>
Downloaded: <date>
Some parts of the notebook use synthetic passengers (made with Python's
`random` module) to test the pipeline. These are labelled "synthetic".

## How to run
1. `pip install -r requirements.txt`
2. Put the Titanic CSV in `data/raw/`
3. Open `notebooks/titanic_survival_analysis.ipynb` and choose Restart & Run All

## Key findings
<add 3 to 5 sentences once you have your real results>

## Limitations
Small sample sizes in the synthetic tests, missing ages imputed with medians,
and results that depend on how sex and embarkation are coded.
