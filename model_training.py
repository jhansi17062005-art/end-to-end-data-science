import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# New flower measurements for 20 types
flower_measurements = {
    'setosa': [[5.1, 3.5, 1.4, 0.2], [4.9, 3.0, 1.4, 0.2], [4.7, 3.2, 1.3, 0.2], [5.0, 3.6, 1.4, 0.2], [5.4, 3.9, 1.7, 0.4]],
    'versicolor': [[7.0, 3.2, 4.7, 1.4], [6.4, 3.2, 4.5, 1.5], [6.9, 3.1, 4.9, 1.5], [5.5, 2.3, 4.0, 1.3], [6.5, 2.8, 4.6, 1.5]],
    'virginica': [[6.3, 3.3, 6.0, 2.5], [5.8, 2.7, 5.1, 1.9], [7.1, 3.0, 5.9, 2.1], [6.3, 2.9, 5.6, 1.8], [6.5, 3.0, 5.8, 2.2]],
    # ... keep the rest as you already have ...
    'lotus': [[6.4, 2.8, 5.6, 2.1], [6.2, 2.7, 5.4, 2.0], [6.3, 2.8, 5.5, 2.1], [6.1, 2.7, 5.3, 2.0], [6.4, 2.9, 5.6, 2.2]]
}

# Prepare dataset
X = []
y = []
for class_name, measurements in flower_measurements.items():
    for measurement in measurements:
        X.append(measurement)
        y.append(class_name)

X = pd.DataFrame(X, columns=['sepal length', 'sepal width', 'petal length', 'petal width'])
y = pd.Series(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=3,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
accuracy = accuracy_score(y_test, preds)
print(f"Model accuracy: {accuracy:.3f}")

# Save
joblib.dump(model, 'iris_model.pkl')
print("Model saved as iris_model.pkl")
