# Student Performance Prediction - Kaggle Competition

A machine learning solution for predicting student exam scores using ensemble methods and advanced feature engineering.

## 🏆 Competition Results

- **Best CV Score**: 8.745692 RMSE
- **Winning Submission**: Generated on 2026-01-14 10:54
- **Model Performance**: Ensemble of LightGBM, XGBoost, and CatBoost

## 📊 Dataset Overview

This project predicts student exam scores based on various academic and lifestyle factors:

### Features
- **Demographics**: Age, Gender, Course
- **Study Patterns**: Study hours, Study method, Class attendance
- **Environment**: Internet access, Facility rating
- **Lifestyle**: Sleep hours, Sleep quality
- **Assessment**: Exam difficulty

### Data Size
- **Training Set**: 630,002 samples
- **Test Set**: 270,002 samples
- **Target**: Exam scores (0-100 range)

## 🚀 Quick Start

Run the competition-winning solution:

```bash
python quick_winning_submission.py
```

This will:
1. Load and preprocess the data
2. Apply advanced feature engineering
3. Train an ensemble of gradient boosting models
4. Generate a submission file with timestamp and CV score

## 🔧 Model Architecture

### Ensemble Strategy
The winning solution uses a weighted ensemble of three powerful models:

- **LightGBM (40% weight)**: Fast gradient boosting with leaf-wise tree growth
- **XGBoost (35% weight)**: Robust gradient boosting with level-wise growth
- **CatBoost (25% weight)**: Handling categorical features naturally

### Feature Engineering
Advanced feature creation includes:

1. **Study Efficiency Metrics**
   - `study_efficiency`: Study hours / Sleep hours ratio
   - `attendance_study_ratio`: Class attendance / Study hours ratio

2. **Sleep Quality Integration**
   - `sleep_quality_hours`: Sleep hours weighted by quality (poor: 0.5, average: 1.0, good: 1.5)

3. **Study Method Effectiveness**
   - `study_method_score`: Effectiveness scores for different study methods
   - `effective_study_hours`: Study hours weighted by method effectiveness

4. **Categorical Encoding**
   - Label encoding for all categorical variables
   - Polynomial features for numerical variables

5. **Feature Interactions**
   - Squared terms for key numerical features
   - Cross-feature ratios and products

### Model Hyperparameters

**LightGBM Configuration**:
```python
{
    'objective': 'regression',
    'metric': 'rmse',
    'num_leaves': 63,
    'learning_rate': 0.03,
    'feature_fraction': 0.85,
    'bagging_fraction': 0.85,
    'n_estimators': 2000
}
```

**XGBoost Configuration**:
```python
{
    'objective': 'reg:squarederror',
    'learning_rate': 0.05,
    'max_depth': 7,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'n_estimators': 800
}
```

**CatBoost Configuration**:
```python
{
    'loss_function': 'RMSE',
    'learning_rate': 0.05,
    'depth': 8,
    'iterations': 1500
}
```

## 📁 Project Structure

```
PSTS/
├── quick_winning_submission.py     # Main competition script
├── data/                          # Dataset files
│   ├── train.csv                  # Training data (630K samples)
│   ├── test.csv                   # Test data (270K samples)
│   ├── sample_submission.csv      # Submission format
│   └── playground-series-s6e1.zip # Original data archive
├── models/                        # Trained model storage
├── notebooks/                     # Analysis notebooks
├── src/                          # Source code modules
├── submissions/                   # Generated submissions
│   └── winning_submission_cv8.745692_20260114_1054.csv
└── README.md                     # This file
```

## 🎯 Cross-Validation Strategy

The solution implements **5-Fold Cross-Validation** with:
- Random state 42 for reproducibility
- Stratified splits for consistent validation
- Early stopping to prevent overfitting
- Ensemble prediction averaging across folds

## 📈 Feature Importance

Key predictive features identified:
1. **Study Hours**: Primary driver of performance
2. **Class Attendance**: Strong correlation with scores
3. **Study Method**: Different methods show varying effectiveness
4. **Sleep Quality**: Impacts cognitive performance
5. **Exam Difficulty**: Adjusts score expectations

## 🔍 Model Validation

- **Metric**: Root Mean Square Error (RMSE)
- **Validation**: 5-fold cross-validation
- **Early Stopping**: Prevents overfitting
- **Score Clipping**: Ensures predictions stay within 0-100 range

## 📋 Requirements

```
pandas
numpy
scikit-learn
lightgbm
xgboost
catboost
warnings
pathlib
datetime
```

## 🏃‍♂️ Running the Code

1. **Setup Environment**:
   ```bash
   pip install pandas numpy scikit-learn lightgbm xgboost catboost
   ```

2. **Prepare Data**: Ensure CSV files are in the `data/` directory

3. **Execute Pipeline**:
   ```bash
   python quick_winning_submission.py
   ```

4. **Check Results**: Submission file will be generated in `submissions/` with timestamp and CV score

## 📊 Performance Metrics

- **Cross-Validation RMSE**: 8.745692
- **Prediction Range**: Clipped to [0, 100]
- **Training Time**: ~10-15 minutes on modern hardware
- **Memory Usage**: Optimized for large datasets

## 🎓 Key Insights

1. **Study Efficiency**: The ratio of study hours to sleep hours is highly predictive
2. **Method Matters**: Coaching and mixed study methods outperform others
3. **Sleep Quality**: Significantly impacts academic performance
4. **Attendance**: Strong positive correlation with exam scores
5. **Feature Interactions**: Combined features provide better predictions than individual ones

## 🔮 Future Improvements

- Advanced feature selection techniques
- Neural network ensemble integration  
- Bayesian optimization for hyperparameters
- Time-based cross-validation splits
- Additional external data sources

## 📄 License

This project is developed for educational and competition purposes.

---

*Ready for Kaggle upload! 🚀*