import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load Dataset
df = pd.read_csv("jobs_in_data.csv")

# Select useful columns
features = [
    "job_title",
    "job_category",
    "experience_level",
    "employee_residence",
    "employment_type",
    "work_setting",
    "company_location",
    "company_size"
]
target = "salary_in_usd"

df = df[features + [target]].copy()  # safe copy

# 2. Preprocessing

# IQR method for salary categories
Q1 = df["salary_in_usd"].quantile(0.25)
Q3 = df["salary_in_usd"].quantile(0.75)

def categorize_salary(s):
    if s <= Q1:
        return "Low"
    elif s <= Q3:
        return "Medium"
    else:
        return "High"

df["salary_category"] = df["salary_in_usd"].apply(categorize_salary)

# Encode categorical variables
label_encoders = {}
for col in features:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Features (X) and Target (y)
X = df[features]
y = df["salary_category"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split (for evaluation only)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Model Training
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM": SVC(kernel="rbf", probability=True, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred_test)
    results[name] = (acc, classification_report(y_test, y_pred_test, output_dict=True), y_pred_test)

# 4. Evaluation & Visualization
for name, (acc, report, y_pred_test) in results.items():
    print(f"\n===== {name} =====")
    print("Accuracy:", acc)
    print(classification_report(y_test, y_pred_test))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_test, labels=["Low", "Medium", "High"])
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Low", "Medium", "High"],
                yticklabels=["Low", "Medium", "High"])
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# 5. Add Predictions for the Full Dataset (no NaN)
df_results = df.copy()
for name, model in models.items():
    y_pred_full = model.predict(X_scaled)  # predict on all rows
    df_results[f"{name}_Predicted"] = y_pred_full

# Show preview of actual vs predicted
print("\n=== Predictions DataFrame Preview (All Rows) ===")
print(df_results[["salary_category", 
                  "Logistic Regression_Predicted", 
                  "Random Forest_Predicted", 
                  "SVM_Predicted"]].head(20))

# Optional: Save results to CSV
df_results.to_csv("salary_predictions.csv", index=False)

# 6. Salary Distribution Visualization
plt.figure(figsize=(8,5))
sns.histplot(df, x="salary_in_usd", hue="salary_category", kde=True, bins=30)
plt.title("Salary Distribution with Categories (IQR method)")
plt.xlabel("Salary in USD")
plt.ylabel("Count")
plt.show()
