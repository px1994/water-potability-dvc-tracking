import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


import pandas as pd
import numpy as np
import pickle
import yaml
from dvclive import Live

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

n_estimators = yaml.safe_load(open('D:\exp-tracking-dvc\dvclive\params.yaml'))['n_estimators'] 

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("c:/Data/project_datasets/water_potability.csv")


# -----------------------------
# Train Test Split
# -----------------------------
train_data, test_data = train_test_split(
    data,
    test_size=0.20,
    random_state=42
)


# -----------------------------
# Function to Fill Missing Values
# -----------------------------
def fill_missing_with_median(df):
    df = df.copy()
    df.fillna(df.median(), inplace=True)
    return df


# -----------------------------
# Data Preprocessing
# -----------------------------
train_processed_data = fill_missing_with_median(train_data)
test_processed_data = fill_missing_with_median(test_data)


# -----------------------------
# Feature Target Split
# -----------------------------
X_train = train_processed_data.iloc[:, :-1].values
y_train = train_processed_data.iloc[:, -1].values

X_test = test_processed_data.iloc[:, :-1].values
y_test = test_processed_data.iloc[:, -1].values


# -----------------------------
# Model Training
# -----------------------------
#n_estimators = 500

clf = RandomForestClassifier(
    n_estimators=n_estimators,
    random_state=42
)

clf.fit(X_train, y_train)


# -----------------------------
# Save Model
# -----------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(clf, f)


# -----------------------------
# Load Model
# -----------------------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)


# -----------------------------
# Prediction
# -----------------------------
y_pred = model.predict(X_test)


# -----------------------------
# Metrics
# -----------------------------
acc = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)


# -----------------------------
# Print Results
# -----------------------------
print("Accuracy:", acc)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)


# -----------------------------
# Log Metrics using DVCLive
# -----------------------------
with Live(save_dvc_exp=True) as live:
    live.log_metric("Accuracy:", acc)
    live.log_metric("Precision:", precision)
    live.log_metric("Recall:", recall)
    live.log_metric("F1 Score:", f1)

    live.log_param('n_estimators',n_estimators)
