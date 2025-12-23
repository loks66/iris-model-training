# src/train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Load dataset
data_path = os.path.join("data", "iris.csv")
df = pd.read_csv(data_path)

# Features and target
X = df[['sepal length', 'sepal width', 'petal length', 'petal width']]
y = df['class']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {accuracy*100:.2f}%")

# Save model
os.makedirs("models", exist_ok=True)
model_path = os.path.join("models", "iris_model.pkl")
joblib.dump(model, model_path)
print(f"Model saved at {model_path}")

