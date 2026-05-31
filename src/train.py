import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from src.preprocess import prepare_features


df = pd.read_csv("data/data.csv")

X, y = prepare_features(df)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

print(f"accuracy: {accuracy}")
print(f"F1: {f1}")

if accuracy < 0.75:
    raise Exception("Accuracy is too low")

if f1 < 0.50:
    raise Exception("F1 score is too low")

joblib.dump(model, "model.pkl")

with open("metrics.txt", "w") as f:
    f.write(f"accuracy={accuracy}\n")
    f.write(f"f1={f1}\n")

print("model saved to model.pkl")
print("metrics saved to metrics.txt")