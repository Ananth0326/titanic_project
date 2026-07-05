# Titanic Survival Project

This project explores the classic Titanic dataset and applies machine learning to predict passenger survival. It also includes an interactive analysis experience that lets you inspect survival patterns and compare different what-if scenarios.

## Overview

The project uses:
- Python
- pandas and NumPy for data handling
- scikit-learn for machine learning models
- matplotlib for visualizations

It trains two classifiers:
- Logistic Regression
- Random Forest Classifier

The script provides two main modules:
1. Phase 1: Survival analysis by class, sex/age, age groups, and family size
2. Phase 2: What-if scenarios that simulate alternate survival outcomes

## Project Files

- `titanic_survival_project.py` - Main script containing data loading, model training, analysis, and interactive menus
- `train.csv` - Titanic dataset used for training and analysis

## Requirements

Install the required Python libraries:

```bash
pip install pandas numpy scikit-learn matplotlib
```

## How to Run

From the project directory, run:

```bash
python titanic_survival_project.py
```

You will see a menu with the following options:
- Phase 1: Normal Predictions
- Phase 2: What-If Scenarios
- Exit

## What the Project Does

### Phase 1
This section explores how survival rates vary across:
- Passenger class
- Sex and age group
- Age categories
- Family size

### Phase 2
This section allows you to test fictional scenarios such as:
- All passengers traveling first class
- All women and children prioritized
- Equalized fares
- VIP passengers prioritized

## Example Output

The program prints survival percentages and displays charts comparing survival patterns across groups.

## License

This project is for educational and personal use.
