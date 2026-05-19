import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import optuna
from sklearn.preprocessing import StandardScaler
import os
import logging
from datetime import datetime

# ==========================================
# Logging Configuration
# ==========================================
log_filename = f"training_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),
        logging.StreamHandler() # Also output to console
    ]
)

def load_data():
    train = pd.read_csv("D:/Y2_2/ML Workshop/project/spaceship-titanic/train.csv")
    test = pd.read_csv("D:/Y2_2/ML Workshop/project/spaceship-titanic/test.csv")
    return train, test

def preprocess(df):
    df = df.copy()
    
    amenities = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    
    # 1. Logic-based imputation:
    # If in CryoSleep, you can't spend money.
    for col in amenities:
        df.loc[df['CryoSleep'] == True, col] = 0.0
        
    # If spending > 0, you cannot be in CryoSleep
    df['Total_Temp'] = df[amenities].sum(axis=1)
    df.loc[df['Total_Temp'] > 0, 'CryoSleep'] = False
    df = df.drop(columns=['Total_Temp'])

    # 2. General Missing Values
    for col in ['HomePlanet', 'CryoSleep', 'Destination', 'VIP']:
        df[col] = df[col].fillna(df[col].mode()[0])
        
    for col in ['Age'] + amenities:
        df[col] = df[col].fillna(df[col].median())
        
    df['Cabin'] = df['Cabin'].fillna('U/9999/U')
    
    # 3. Feature Engineering
    df[['Deck', 'Num', 'Side']] = df['Cabin'].str.split('/', expand=True)
    df['Num'] = df['Num'].astype(int)
    
    # Age Groups (Binning)
    df['AgeGroup'] = pd.cut(df['Age'], bins=[-1, 12, 18, 25, 35, 50, 100], labels=[0, 1, 2, 3, 4, 5]).astype(int)
    
    df['TotalExpenditure'] = df[amenities].sum(axis=1)
    df['NoSpending'] = (df['TotalExpenditure'] == 0).astype(int)
    
    df['Group'] = df['PassengerId'].apply(lambda x: x.split('_')[0])
    group_counts = df['Group'].value_counts().to_dict()
    df['GroupSize'] = df['Group'].map(group_counts)
    
    # Is Alone?
    df['IsAlone'] = (df['GroupSize'] == 1).astype(int)
    
    # 4. Encoding
    df['CryoSleep'] = df['CryoSleep'].astype(int)
    df['VIP'] = df['VIP'].astype(int)
    if 'Transported' in df.columns:
        df['Transported'] = df['Transported'].fillna(-1).astype(int)
        
    categorical_cols = ['HomePlanet', 'Destination', 'Deck', 'Side']
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Convert boolean one-hot encoded columns to integers (0/1) to support algorithms that do not support bool types
    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(int)
    
    drop_cols = ['PassengerId', 'Cabin', 'Name', 'Group']
    df = df.drop(columns=drop_cols)
    
    return df

def main():
    logging.info("Loading & Preprocessing Data...")
    train, test = load_data()
    
    train['is_train'] = 1
    test['is_train'] = 0
    combined = pd.concat([train, test], ignore_index=True)
    
    processed_combined = preprocess(combined)
    
    train_processed = processed_combined[processed_combined['is_train'] == 1].drop(columns=['is_train'])
    test_processed = processed_combined[processed_combined['is_train'] == 0].drop(columns=['is_train', 'Transported'])
    
    X = train_processed.drop(columns=['Transported'])
    y = train_processed['Transported']
    
    # ==========================================
    # Plugin: Feature Selection (based on LightGBM feature importance)
    # ==========================================
    logging.info("Applying Feature Selection Plugin...")
    # Train a basic LightGBM model to evaluate feature importance
    selector_model = LGBMClassifier(n_estimators=100, random_state=42, verbose=-1, n_jobs=-1)
    selector_model.fit(X, y)
    
    # Get feature importances and sort
    feature_importances = pd.DataFrame({
        'Feature': X.columns,
        'Importance': selector_model.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    
    # Remove redundant features with 0 importance or ranked in the bottom 10%
    num_features_to_keep = int(len(X.columns) * 0.9)
    top_features = feature_importances[feature_importances['Importance'] > 0].head(num_features_to_keep)['Feature'].tolist()
    
    logging.info(f"Original Features: {len(X.columns)} | Selected Features: {len(top_features)}")
    logging.info(f"Dropped Features: {set(X.columns) - set(top_features)}")
    
    # Keep only the selected important features
    X = X[top_features]
    test_processed = test_processed[top_features]
    
    logging.info("Starting 5-Fold CV Ensemble (CatBoost, LGBM, SVM, KNN)...")
    
    # Record all currently used model parameters and weight configurations
    WEIGHTS = {'CatBoost': 0.38, 'LightGBM': 0.22, 'SVM': 0.25, 'KNN': 0.15}
    
    CAT_PARAMS = {'iterations': 470, 'depth': 5, 'learning_rate': 0.03, 'l2_leaf_reg': 3.0, 'verbose': 0, 'random_seed': 42}
    LGB_PARAMS = {'n_estimators': 470, 'max_depth': 5, 'num_leaves':25,'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.8, 'random_state': 42, 'n_jobs': -1}
    SVM_PARAMS = {'C': 1.0, 'kernel': 'poly', 'probability': True, 'random_state': 42}
    KNN_PARAMS = {'n_neighbors': 17, 'weights': 'distance', 'n_jobs': -1}
    
    model_params = {
        'CatBoost': CAT_PARAMS,
        'LightGBM': LGB_PARAMS,
        'SVM': SVM_PARAMS,
        'KNN': KNN_PARAMS
    }
    
    logging.info("==========================================")
    logging.info(f"Ensemble Weights: {WEIGHTS}")
    logging.info("Model Hyperparameters:")
    for model_name, params in model_params.items():
        logging.info(f"  - {model_name}: {params}")
    logging.info("==========================================")
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    test_preds_probs = np.zeros(len(test_processed))
    fold_scores = []
    
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]
        
        # SVM requires strictly scaled data
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_va_scaled = scaler.transform(X_va)
        test_scaled = scaler.transform(test_processed)
        
        # 1. CatBoost
        cat = CatBoostClassifier(**CAT_PARAMS)
        cat.fit(X_tr, y_tr)
        
        # 2. LightGBM
        lgb = LGBMClassifier(**LGB_PARAMS)
        lgb.fit(X_tr, y_tr)
        
        # 3. SVM
        svm = SVC(**SVM_PARAMS)
        svm.fit(X_tr_scaled, y_tr)
        
        # 4. KNN (Directly use Scaled original high-dimensional features)
        knn = KNeighborsClassifier(**KNN_PARAMS)
        knn.fit(X_tr_scaled, y_tr)
        
        p_cat = cat.predict_proba(X_va)[:, 1]
        p_lgb = lgb.predict_proba(X_va)[:, 1]
        p_svm = svm.predict_proba(X_va_scaled)[:, 1]
        p_knn = knn.predict_proba(X_va_scaled)[:, 1]
        
        # Weighted ensemble
        p_avg = (p_cat * WEIGHTS['CatBoost']) + (p_lgb * WEIGHTS['LightGBM']) + (p_svm * WEIGHTS['SVM']) + (p_knn * WEIGHTS['KNN'])
        
        # Find the optimal threshold (Threshold Adjustment)
        best_threshold = 0.5
        best_acc = 0
        for th in np.arange(0.45, 0.56, 0.01):
            preds = (p_avg >= th).astype(int)
            from sklearn.metrics import accuracy_score
            acc = accuracy_score(y_va, preds)
            if acc > best_acc:
                best_acc = acc
                best_threshold = th
        
        preds = (p_avg >= best_threshold).astype(int)
        fold_scores.append(best_acc)
        logging.info(f"Fold {fold+1}/5 | Acc: {best_acc:.4f} (Threshold: {best_threshold:.2f})")
        
        # Predict on test set and add to the ensemble average
        test_preds_probs += ((cat.predict_proba(test_processed)[:, 1] * WEIGHTS['CatBoost']) + 
                             (lgb.predict_proba(test_processed)[:, 1] * WEIGHTS['LightGBM']) + 
                             (svm.predict_proba(test_scaled)[:, 1] * WEIGHTS['SVM']) +
                             (knn.predict_proba(test_scaled)[:, 1] * WEIGHTS['KNN'])) / skf.n_splits
                             
    mean_acc = np.mean(fold_scores)
    logging.info(f"CV Complete. Mean Accuracy: {mean_acc:.4f}")
    
    logging.info("Generating final submission...")
    
    # ==========================================
    # Boundary Conditions (Post-processing): Threshold Adjustment
    # ==========================================
    logging.info("Applying post-processing boundary conditions (Threshold Adjustment)...")
    
    # 1. Calculate the true ratio of True (Transported) in the training set
    train_true_ratio = y.mean()
    logging.info(f"Training Set 'Transported' Ratio: {train_true_ratio:.4f}")
    
    # 2. If we use 0.5 as the threshold, how many True will be predicted in the test set?
    test_true_ratio_at_05 = np.mean(test_preds_probs >= 0.5)
    logging.info(f"Test Set Predicted Ratio (Threshold 0.5): {test_true_ratio_at_05:.4f}")
    
    # 3. Dynamically find the optimal threshold so that the predicted ratio of the test set is as close as possible to the true ratio of the training set
    # We search within a reasonable range (0.45 to 0.55)
    best_threshold = 0.50
    min_diff = abs(test_true_ratio_at_05 - train_true_ratio)
    
    for threshold in np.arange(0.45, 0.56, 0.01):
        ratio = np.mean(test_preds_probs >= threshold)
        diff = abs(ratio - train_true_ratio)
        if diff < min_diff:
            min_diff = diff
            best_threshold = threshold
            
    logging.info(f"Optimal Threshold Found: {best_threshold:.2f} (Aligns test ratio closer to train ratio)")
    
    # 4. Generate the final prediction using the optimal threshold found
    test_preds = (test_preds_probs >= best_threshold).astype(bool)
    
    submission = pd.DataFrame({
        'PassengerId': test['PassengerId'],
        'Transported': test_preds
    })
    
    submission.to_csv('submission.csv', index=False)
    logging.info("New submission saved to submission.csv")
    logging.info(f"All logs have been automatically saved to: {log_filename}")

if __name__ == '__main__':
    main()