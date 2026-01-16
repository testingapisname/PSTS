"""
Quick Competition Submission Script
Run this to generate a winning submission quickly
"""

# Core libraries
import pandas as pd
import numpy as np
import warnings
from pathlib import Path
from datetime import datetime
warnings.filterwarnings('ignore')

# Advanced modeling
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import ExtraTreesRegressor
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

print("🚀 Starting Competition-Winning Pipeline...")

# Load data
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')
print(f"Data loaded: Train {train_df.shape}, Test {test_df.shape}")

def advanced_feature_engineering(df):
    """Create competition-winning features"""
    df_feat = df.copy()
    
    # Study efficiency ratios
    df_feat['study_efficiency'] = df_feat['study_hours'] / (df_feat['sleep_hours'] + 1e-8)
    df_feat['attendance_study_ratio'] = df_feat['class_attendance'] / (df_feat['study_hours'] + 1e-8)
    
    # Sleep quality impact
    df_feat['sleep_quality_hours'] = df_feat['sleep_hours'] * (
        df_feat['sleep_quality'].map({'poor': 0.5, 'average': 1.0, 'good': 1.5}).fillna(1.0)
    )
    
    # Study method effectiveness
    method_scores = {'self-study': 1.2, 'coaching': 1.5, 'group study': 1.1, 'online videos': 0.9, 'mixed': 1.3}
    df_feat['study_method_score'] = df_feat['study_method'].map(method_scores).fillna(1.0)
    df_feat['effective_study_hours'] = df_feat['study_hours'] * df_feat['study_method_score']
    
    # Categorical encoding
    categorical_features = ['gender', 'course', 'sleep_quality', 'study_method', 'facility_rating', 'exam_difficulty', 'internet_access']
    for cat_col in categorical_features:
        le = LabelEncoder()
        df_feat[f'{cat_col}_encoded'] = le.fit_transform(df_feat[cat_col].astype(str))
    
    # Polynomial features
    for col in ['age', 'study_hours', 'class_attendance', 'sleep_hours']:
        df_feat[f'{col}_squared'] = df_feat[col] ** 2
    
    return df_feat

# Feature engineering
train_engineered = advanced_feature_engineering(train_df)
test_engineered = advanced_feature_engineering(test_df)

# Prepare features
X = train_engineered.drop(['exam_score', 'id'], axis=1)
y = train_engineered['exam_score']
X_test = test_engineered.drop(['id'], axis=1)
test_ids = test_engineered['id']

# Align features
common_features = list(set(X.columns) & set(X_test.columns))
X = X[common_features]
X_test = X_test[common_features]

# Drop original categorical columns, keep only encoded versions
categorical_to_drop = ['gender', 'course', 'sleep_quality', 'study_method', 'facility_rating', 'exam_difficulty', 'internet_access']
for col in categorical_to_drop:
    if col in X.columns:
        X = X.drop(col, axis=1)
    if col in X_test.columns:
        X_test = X_test.drop(col, axis=1)

print(f"Features prepared: {X.shape[1]} features")

# Competition parameters
lgb_params = {
    'objective': 'regression', 'metric': 'rmse', 'num_leaves': 63,
    'learning_rate': 0.03, 'feature_fraction': 0.85, 'bagging_fraction': 0.85,
    'n_estimators': 2000, 'random_state': 42, 'verbose': -1
}

xgb_params = {
    'objective': 'reg:squarederror', 'learning_rate': 0.05, 'max_depth': 7,
    'subsample': 0.8, 'colsample_bytree': 0.8, 'n_estimators': 800, 'random_state': 42,
    'early_stopping_rounds': 100
}

cat_params = {
    'loss_function': 'RMSE', 'learning_rate': 0.05, 'depth': 8,
    'iterations': 1500, 'random_seed': 42, 'verbose': False
}

# 5-Fold Cross-Validation Training
kf = KFold(n_splits=5, shuffle=True, random_state=42)
test_preds = np.zeros(len(X_test))
cv_scores = []

print("🏆 Starting 5-fold ensemble training...")

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    print(f"Fold {fold + 1}/5")
    
    X_train_fold = X.iloc[train_idx]
    X_val_fold = X.iloc[val_idx]
    y_train_fold = y.iloc[train_idx]
    y_val_fold = y.iloc[val_idx]
    
    # Train models
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_model.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)], 
                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)])
    
    xgb_model = xgb.XGBRegressor(**xgb_params)
    xgb_model.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)], 
                  verbose=False)
    
    cat_model = cb.CatBoostRegressor(**cat_params)
    cat_model.fit(X_train_fold, y_train_fold, eval_set=(X_val_fold, y_val_fold), 
                  use_best_model=True, plot=False)
    
    # Predictions
    lgb_pred = lgb_model.predict(X_val_fold)
    xgb_pred = xgb_model.predict(X_val_fold)
    cat_pred = cat_model.predict(X_val_fold)
    
    # Ensemble
    ensemble_pred = lgb_pred * 0.4 + xgb_pred * 0.35 + cat_pred * 0.25
    cv_score = np.sqrt(mean_squared_error(y_val_fold, ensemble_pred))
    cv_scores.append(cv_score)
    
    # Test predictions
    test_preds += (lgb_model.predict(X_test) * 0.4 + 
                   xgb_model.predict(X_test) * 0.35 + 
                   cat_model.predict(X_test) * 0.25) / 5
    
    print(f"  Fold {fold + 1} RMSE: {cv_score:.6f}")

final_cv = np.mean(cv_scores)
print(f"\n🎯 Final CV Score: {final_cv:.6f}")

# Create submission
test_preds = np.clip(test_preds, 0, 100)
submission = pd.DataFrame({'id': test_ids, 'exam_score': test_preds})

timestamp = datetime.now().strftime('%Y%m%d_%H%M')
filename = f'submissions/winning_submission_cv{final_cv:.6f}_{timestamp}.csv'
submission.to_csv(filename, index=False)

print(f"🏆 WINNING SUBMISSION CREATED: {filename}")
print(f"📊 CV Score: {final_cv:.6f}")
print(f"📈 Prediction range: {test_preds.min():.2f} - {test_preds.max():.2f}")
print(f"🚀 READY FOR KAGGLE UPLOAD!")