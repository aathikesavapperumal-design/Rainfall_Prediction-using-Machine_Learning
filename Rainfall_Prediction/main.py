
import pandas as pd
df = pd.read_csv("dataset/weatherAUS.csv")


print("RAINFALL PREDICTION PROJECT")

print("\nFirst 5 Records:")
print(df.head())


print("\nDataset Information:")
print(df.info())


print("\nDataset Shape:")
print(df.shape)

print("\nMISSING VALUES IN DATASET")

print(df.isnull().sum())

print("\nTOTAL MISSING VALUES")

print(df.isnull().sum().sum())

print("\nRAINFALL DISTRIBUTION")

print(df["RainTomorrow"].value_counts())




#2nd Step
import matplotlib.pyplot as plt

rain_counts = df["RainTomorrow"].value_counts()

plt.figure(figsize=(7, 5))
rain_counts.plot(kind="bar")

plt.title("Rainfall Prediction Distribution")
plt.xlabel("Rain Tomorrow")
plt.ylabel("Number of Records")

plt.xticks(rotation=0)

plt.tight_layout()

plt.show()

#3rd Procedure

df = df.dropna(subset=["RainTomorrow"])

print("\nAFTER REMOVING MISSING TARGET VALUES")
print("Dataset Shape:", df.shape)
print("\nRainfall Distribution")
print(df["RainTomorrow"].value_counts())

#4th Procedure
# Input variables
X = df.drop(columns=["RainTomorrow", "Date"])

# Output variable
y = df["RainTomorrow"]

print("\nINPUT AND OUTPUT SEPARATION")
print("Input Shape:", X.shape)
print("Output Shape:", y.shape)
print("\nINPUT COLUMNS")
print(X.columns.tolist())

#5th Procedure

# Find numerical columns
numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns

# Find categorical columns
categorical_columns = X.select_dtypes(
    include=["str"]
).columns
print("\nNUMERICAL COLUMNS")
print(list(numerical_columns))
print("\nCATEGORICAL COLUMNS")
print(list(categorical_columns))
print("\nTOTAL NUMERICAL COLUMNS:", len(numerical_columns))
print("TOTAL CATEGORICAL COLUMNS:", len(categorical_columns))


#6th Procedure
# Step 11: Train Test Split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("\nTRAIN TEST SPLIT")
print("Training Input:", X_train.shape)
print("Testing Input:", X_test.shape)
print("Training Output:", y_train.shape)
print("Testing Output:", y_test.shape)

#7th Procedure

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
# Numerical data preprocessing
numerical_transformer = SimpleImputer(strategy="median")

# Categorical data preprocessing
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing methods
preprocessor = ColumnTransformer([
    ("num", numerical_transformer, numerical_columns),
    ("cat", categorical_transformer, categorical_columns)
])

# Prepare training and testing data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
print("\nDATA PREPROCESSING COMPLETED")
print("Training Data Shape:", X_train_processed.shape)
print("Testing Data Shape:", X_test_processed.shape)

from sklearn.pipeline import Pipeline


#8th Procedure

from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)
# Train the model
print("\nTRAINING RANDOM FOREST MODEL...")
model.fit(X_train_processed, y_train)
print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")


#9th Procedure

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

y_pred = model.predict(X_test_processed)

print("\nMODEL EVALUATION")
print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


#10th Procedure

import joblib
joblib.dump(model, "rainfall_model.pkl")
joblib.dump(preprocessor, "preprocessor.pkl")
print("\nMODEL SAVED SUCCESSFULLY!")

# Step 16: Verify Saved Model Files

import os

print("\nSAVED MODEL FILES CHECK")
print("Rainfall Model:",
      os.path.exists("rainfall_model.pkl"))
print("Preprocessor:",
      os.path.exists("preprocessor.pkl"))