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
Source: (https://github.com/datasciencedojo/datasets/blob/master/titanic.csv)
Some parts of the notebook use synthetic passengers (made with Python's
`random` module) to test the pipeline. These are labelled "synthetic".

## How to run
1. `pip install -r requirements.txt`
2. Put the Titanic CSV in `data/raw/`
3. Open `notebooks/titanic_survival_analysis.ipynb` and choose Restart & Run All

## Key findings
Sex was the strongest predictor of survival: it had the highest information gain (0.218 bits, from a base entropy of 0.961), and women survived at 97%, 92% and 50% in classes 1, 2 and 3, against 37%, 16% and 14% for men. 
Class was the second factor, since third-class women fared far worse than first- and second-class women, and port of embarkation added little once sex and class were known.

The from-scratch tree reduced to a simple rule: predict death for every man and survival for every woman except those in third class who embarked at Southampton. 

On the 223-row test set, an unlimited-depth tree overfit badly (train 0.979, test 0.744), while a depth-3 tree generalised best (0.771, gap 0.060), just above the 0.614 majority-class baseline. 

Under label noise the shallow tree held up (test 0.732 at 30% flipped labels), whereas the unlimited tree and random forest fell to 0.626 and 0.641 because they memorised the wrong labels.

## Limitations
Small synthetic tests: The synthetic passengers (100 rows, 15 missing ages) were only used to check that the pipeline works. Their results say nothing about the real Titanic data.

Imputed ages: Missing ages were filled with per-class medians. This shrinks the age variance and may hide real differences between passengers, particularly for children, who had higher survival rates.

Single train/test split: All model results come from one split (668 train, 223 test). A difference of 0.014 in test accuracy is about 3 passengers, so the ranking of the random forest (0.785) and the depth-3 tree (0.771) is not reliable. Cross-validation or repeated random splits would give more trustworthy comparisons.

Label noise experiment: Noise was added to training labels only and at a few fixed levels (0-30%), with one run per setting. Real mislabelling is rarely random, so these results show the general direction of overfitting rather than exact figures.

Correlation, not causation: Survival patterns by sex and class reflect the evacuation conditions that night, such as the women-and-children-first policy and lifeboat access by deck location. The models describe these patterns but do not explain them.

Simple from-scratch tree: The decision tree built from scratch splits only on categorical features (Sex, Pclass, Embarked). It ignores age and fare, so it is less accurate than a model that uses them.
