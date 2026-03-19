import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Load Data
df = pd.read_csv('data.csv')

# Preprocessing: Drop unnecessary columns
df_model = df.drop(['step', 'nameOrig', 'nameDest', 'isFlaggedFraud'], axis=1)

# Define features
categorical_features = ['type']
numeric_features = ['amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']

X = df_model.drop('isFraud', axis=1)
y = df_model['isFraud']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

# Create Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first'), categorical_features)
    ])

# Calculate class imbalance ratio for XGBoost
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_ratio = neg_count / pos_count

# Create Pipeline with XGBoost (scale_pos_weight handles class imbalance)
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', XGBClassifier(
        scale_pos_weight=scale_ratio,
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        eval_metric='logloss',
        random_state=42
    ))
])

# Train
pipeline.fit(X_train, y_train)

# --- Threshold Tuning via Precision-Recall Curve ---
from sklearn.metrics import precision_recall_curve

y_probs = pipeline.predict_proba(X_test)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_test, y_probs)

# Find threshold that catches at least 80% of fraud (recall >= 0.80)
target_recall = 0.80
valid = recalls[:-1] >= target_recall
best_idx = np.where(valid)[0][-1]  # highest threshold that still meets recall target
best_threshold = float(thresholds[best_idx])

print(f"Optimal threshold: {best_threshold:.4f}")
print(f"Precision at threshold: {precisions[best_idx]:.4f}")
print(f"Recall at threshold: {recalls[best_idx]:.4f}")

# Export model + threshold together
joblib.dump({'model': pipeline, 'threshold': best_threshold}, 'fraud_detection_pipeline.pkl')
print(f"Model and threshold saved as fraud_detection_pipeline.pkl")