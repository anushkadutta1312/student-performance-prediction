import pandas as pd

# Load the student performance dataset
df = pd.read_csv("student-mat.csv", sep=";")

# Display the first five rows
print(df.head())

# Display the number of rows and columns
print("\nDataset Shape:", df.shape)
# Understand the dataset
print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())
# Analyse final student grades
print("\nFinal Grade Distribution:")
print(df["G3"].value_counts().sort_index())

# Plot the distribution of final grades
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.hist(df["G3"], bins=11, edgecolor="black")

plt.title("Distribution of Final Student Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")

plt.show()
# Analyse study time and final grades

plt.figure(figsize=(8, 5))

plt.scatter(df["studytime"], df["G3"])

plt.title("Study Time vs Final Grade")
plt.xlabel("Study Time")
plt.ylabel("Final Grade (G3)")

plt.show()
# Select input features and target variable

X = df.drop(["G1", "G2", "G3"], axis=1)

y = df["G3"]

# Display input features and target
print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

print("\nNumber of Input Features:", X.shape[1])
# Separate numerical and categorical features

categorical_features = X.select_dtypes(include=["str"]).columns

numerical_features = X.select_dtypes(include=["number"]).columns

print("\nCategorical Features:")
print(list(categorical_features))

print("\nNumerical Features:")
print(list(numerical_features))

print("\nNumber of Categorical Features:", len(categorical_features))
print("Number of Numerical Features:", len(numerical_features))
# Split the dataset into training and testing sets

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Display the shapes of training and testing data

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)
# Prepare the data for machine learning

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Convert categorical features into numerical values
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numerical", "passthrough", numerical_features)
    ]
)

print("\nData Preprocessing Setup:")
print("Categorical encoding: One-Hot Encoding")
print("Numerical processing: Passthrough")
print("Preprocessing setup completed successfully!")
# Build the Random Forest Regression model

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

# Create the machine learning pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ))
])

print("\nRandom Forest Model:")
print("Number of Trees: 200")
print("Model pipeline created successfully!")
# Train the Random Forest model

model.fit(X_train, y_train)

print("\nModel Training:")
print("Random Forest model trained successfully!")
# Make predictions using the trained model

y_pred = model.predict(X_test)

print("\nPredicted Grades:")
print(y_pred[:10])

print("\nActual Grades:")
print(y_test[:10].values)
# Evaluate the performance of the model

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

r2 = r2_score(y_test, y_pred)

# Display evaluation results
print("\nModel Evaluation Results:")
print("Mean Absolute Error (MAE):", round(mae, 2))
print("Root Mean Squared Error (RMSE):", round(rmse, 2))
print("R2 Score:", round(r2, 2))
# Visualise actual vs predicted grades

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

# Draw the ideal prediction line
plt.plot([0, 20], [0, 20], linestyle="--")

plt.title("Actual vs Predicted Student Grades")
plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")

plt.xlim(0, 20)
plt.ylim(0, 20)

plt.show()
# Store baseline model performance

baseline_mae = mae
baseline_rmse = rmse
baseline_r2 = r2

print("\nBaseline Model Performance:")
print("MAE:", round(baseline_mae, 2))
print("RMSE:", round(baseline_rmse, 2))
print("R2 Score:", round(baseline_r2, 2))
# Compare different Random Forest models

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

models = {
    "Model 1": RandomForestRegressor(
        n_estimators=100, random_state=42
    ),
    "Model 2": RandomForestRegressor(
        n_estimators=300, random_state=42
    ),
    "Model 3": RandomForestRegressor(
        n_estimators=200, max_depth=5, random_state=42
    )
}

print("\nModel Comparison:")

for name, regressor in models.items():

    comparison_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", regressor)
    ])

    comparison_model.fit(X_train, y_train)

    predictions = comparison_model.predict(X_test)

    model_mae = mean_absolute_error(y_test, predictions)
    model_rmse = np.sqrt(mean_squared_error(y_test, predictions))
    model_r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print("MAE:", round(model_mae, 2))
    print("RMSE:", round(model_rmse, 2))
    print("R2 Score:", round(model_r2, 2))
    # Visualise model comparison

model_names = [
    "Baseline",
    "100 Trees",
    "300 Trees",
    "Depth 5"
]

mae_values = [baseline_mae, 3.00, 2.99, 3.14]

plt.figure(figsize=(8, 5))

plt.bar(model_names, mae_values)

plt.title("Comparison of Random Forest Models")
plt.xlabel("Model Configuration")
plt.ylabel("Mean Absolute Error (MAE)")

plt.show()
# Analyse feature importance

import pandas as pd

# Get feature importance from the trained baseline model
feature_names = model.named_steps["preprocessor"].get_feature_names_out()

importance_values = model.named_steps["regressor"].feature_importances_

# Create a DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Sort features by importance
importance_df = importance_df.sort_values(
    by="Importance", ascending=False
)

# Display top 10 important features
print("\nTop 10 Important Features:")
print(importance_df.head(10))
# Plot Top 10 Feature Importances

top_features = importance_df.head(10).sort_values(
    by="Importance"
)

plt.figure(figsize=(9, 6))
plt.barh(top_features["Feature"], top_features["Importance"])

plt.title("Top 10 Features Influencing Student Grade Predictions")
plt.xlabel("Feature Importance")
plt.ylabel("Features")

plt.tight_layout()
plt.show()
# Feature Importance Graph

top_features = importance_df.head(10).sort_values(
    "Importance"
)

plt.figure(figsize=(9, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 10 Features Influencing Student Grade Predictions")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")

plt.tight_layout()
plt.show()
# Save the trained model

import joblib

joblib.dump(model, "student_performance_model.pkl")

print("\nModel saved successfully!")
# Load the saved model

loaded_model = joblib.load("student_performance_model.pkl")

# Make predictions using the loaded model

sample_predictions = loaded_model.predict(X_test)

print("\nPredictions using saved model:")
print(sample_predictions[:5])