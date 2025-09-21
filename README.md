# Codsoft# titanic_model.py
# Titanic Survival Prediction Model
# Author: Your Name
# Upload-ready script for GitHub

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# -------------------------------
# Step 1: Load data
# -------------------------------
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# -------------------------------
# Step 2: Data Cleaning
# -------------------------------
# Fill missing values
train["Age"].fillna(train["Age"].median(), inplace=True)
test["Age"].fillna(test["Age"].median(), inplace=True)

train["Embarked"].fillna(train["Embarked"].mode()[0], inplace=True)
test["Embarked"].fillna(test["Embarked"].mode()[0], inplace=True)

test["Fare"].fillna(test["Fare"].median(), inplace=True)

# Drop less useful columns
train = train.drop(columns=["Cabin", "Ticket", "Name", "PassengerId"])
test_passenger_ids = test["PassengerId"]
test = test.drop(columns=["Cabin", "Ticket", "Name", "PassengerId"])

# Encode categorical columns
for col in ["Sex", "Embarked"]:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col])
    test[col] = le.transform(test[col])

# -------------------------------
# Step 3: Features & Target
# -------------------------------
X = train.drop("Survived", axis=1)
y = train["Survived"]

# -------------------------------
# Step 4: Train/Validation Split
# -------------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Step 5: Train Model
# -------------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Validation
y_pred = model.predict(X_val)
print("Validation Accuracy:", accuracy_score(y_val, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred))

# -------------------------------
# Step 6: Predict on Test Set
# -------------------------------
test_predictions = model.predict(test)

submission = pd.DataFrame({
    "PassengerId": test_passenger_ids,
    "Survived": test_predictions
})

submission.to_csv("titanic_submission.csv", index=False)
print("✅ Submission file 'titanic_submission.csv' created!")
