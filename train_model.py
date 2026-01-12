import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# 1. Load dataset
df = pd.read_csv('data/indian_liver_patient.csv')

# 2. Preprocessing
df['Albumin_and_Globulin_Ratio'] = df['Albumin_and_Globulin_Ratio'].fillna(
    df['Albumin_and_Globulin_Ratio'].mean()
)

# Convert Gender to numbers
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])

# Save gender encoder
with open('models/gender_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

# 3. Features & target
X = df.drop('Dataset', axis=1)
y = df['Dataset'].map({1: 1, 2: 0})

# Save feature names
pickle.dump(X.columns.tolist(), open('models/feature_names.pkl', 'wb'))

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Save model
with open('models/liver_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model trained and saved successfully")