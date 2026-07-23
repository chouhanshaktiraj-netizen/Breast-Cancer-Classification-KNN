"""
Breast Cancer Classification using K-Nearest Neighbors (KNN)
=============================================================
Author: Shaktiraj Singh Chouhan
Integrated M.Tech in Artificial Intelligence, VIT Bhopal University

Predicts whether a breast tumor is Malignant (M) or Benign (B)
based on diagnostic measurements from the Breast Cancer Wisconsin
Diagnostic Dataset.
"""

import sys
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def show_plot(block: bool = False) -> None:
    """
    Display the current matplotlib figure.
    If *block* is True, the program waits for the user to close the window.
    If *block* is False, the user is prompted in the terminal to press Enter.
    """
    if "inline" in matplotlib.get_backend():
        plt.show(block=False)
        plt.close()
        return
    plt.show(block=block)
    if not block:
        input("Press Enter to continue...")
    plt.close()


def main() -> None:
    # =========================================================================
    # Task 1: Data Understanding
    # =========================================================================

    # Load Dataset
    try:
        df = pd.read_csv("data.csv")
    except FileNotFoundError:
        print(
            "ERROR: 'data.csv' not found.\n"
            "Please download the dataset from Kaggle:\n"
            "https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data\n"
            "and place 'data.csv' in the project directory.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Display first five records
    print("========== First Five Records ==========")
    print(df.head())

    # Dataset Shape
    print("\n========== Dataset Shape ==========")
    print(df.shape)

    # Numerical Features
    print("\n========== Numerical Features ==========")
    numerical_features = df.select_dtypes(include=np.number).columns
    print(numerical_features)

    # Target Variable
    print("\n========== Target Variable ==========")
    print(df["diagnosis"].value_counts())

    # Dataset Information
    print("\n========== Dataset Information ==========")
    df.info()

    # Summary Statistics
    print("\n========== Summary Statistics ==========")
    print(df.describe())

    # Visualize Target Variable
    plt.figure(figsize=(6, 4))
    sns.countplot(x="diagnosis", data=df)
    plt.title("Diagnosis Distribution")
    plt.xlabel("Diagnosis")
    plt.ylabel("Count")
    show_plot()

    # =========================================================================
    # Task 2: Data Preprocessing
    # =========================================================================

    print("\n========== Missing Values ==========")
    print(df.isnull().sum())

    # Remove unnecessary columns
    df.drop(columns=["id", "Unnamed: 32"], inplace=True, errors="ignore")

    print("\n========== Columns After Removing Unnecessary Columns ==========")
    print(df.columns)

    # Encode target variable: Malignant (M) -> 1, Benign (B) -> 0
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

    print("\n========== Encoded Target Variable ==========")
    print(df["diagnosis"].value_counts())

    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"]

    # Standardize numerical features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("\n========== Feature Scaling Completed ==========")

    # Split into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    print("\nTraining Set Shape:", X_train.shape)
    print("Testing Set Shape:", X_test.shape)

    # =========================================================================
    # Task 3: Model Development
    # =========================================================================

    # Create KNN model with K = 5
    knn = KNeighborsClassifier(n_neighbors=5)

    # Train the model
    knn.fit(X_train, y_train)

    print("\n========== Model Training ==========")
    print("KNN model trained successfully!")

    # Predict on test data
    y_pred = knn.predict(X_test)

    print("\n========== Predictions ==========")
    print(y_pred)

    # =========================================================================
    # Task 4: Model Evaluation
    # =========================================================================

    # Evaluation Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n========== Model Evaluation ==========")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    print("\n========== Confusion Matrix ==========")
    print(cm)

    print("\n========== Classification Report ==========")
    print(classification_report(y_test, y_pred))

    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign", "Malignant"],
        yticklabels=["Benign", "Malignant"],
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    show_plot()


if __name__ == "__main__":
    main()

