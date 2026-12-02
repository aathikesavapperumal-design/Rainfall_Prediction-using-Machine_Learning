import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset and saved artifacts
df = pd.read_csv("dataset/weatherAUS.csv").dropna(subset=["RainTomorrow"])
X = df.drop(columns=["Date", "RainTomorrow"], errors="ignore")
y = df["RainTomorrow"]  # Keep as 'Yes' / 'No' to match your trained model

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

preprocessor = joblib.load("preprocessor.pkl")
model = joblib.load("rainfall_model.pkl")

X_test_processed = preprocessor.transform(X_test)
y_pred = model.predict(X_test_processed)

# 1. Print Metrics
print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Classification Report:\n", classification_report(y_test, y_pred))

# 2. Save Confusion Matrix Image
cm = confusion_matrix(y_test, y_pred, labels=["No", "Yes"])
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No Rain", "Rain"], yticklabels=["No Rain", "Rain"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("Saved confusion_matrix.png")