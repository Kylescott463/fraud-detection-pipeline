import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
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

# Create Pipeline with Balanced Class Weight 
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000))
])

# Train and Export
pipeline.fit(X_train, y_train)
joblib.dump(pipeline, 'fraud_detection_pipeline.pkl')
print("Model trained and saved as fraud_detection_pipeline.pkl")