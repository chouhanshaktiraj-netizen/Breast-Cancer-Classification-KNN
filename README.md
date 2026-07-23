# 🩺 Breast Cancer Classification using K-Nearest Neighbors (KNN)

A Machine Learning project that predicts whether a breast tumor is **Malignant (M)** or **Benign (B)** using the **K-Nearest Neighbors (KNN)** classification algorithm. The project demonstrates the complete machine learning workflow, including data preprocessing, feature scaling, model training, prediction, and performance evaluation.

---

## 📌 Project Overview

Breast cancer is one of the most common cancers worldwide. Early and accurate diagnosis can significantly improve treatment outcomes. This project uses the **Breast Cancer Wisconsin Diagnostic Dataset** to build a KNN classifier capable of distinguishing between malignant and benign tumors based on diagnostic measurements.

---

## 🎯 Objective

* Load and explore the Breast Cancer Wisconsin Diagnostic Dataset.
* Perform data preprocessing and feature scaling.
* Train a K-Nearest Neighbors (KNN) classifier.
* Predict tumor categories on unseen test data.
* Evaluate the model using multiple performance metrics.

---

## 📂 Dataset

**Dataset:** Breast Cancer Wisconsin Diagnostic Dataset

**Source:** Kaggle

https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data

**Dataset Information**

* Total Samples: **569**
* Features: **30 Numerical Features**
* Target Classes:

  * **Malignant (M)**
  * **Benign (B)**

> **Note:** The dataset is **not included** in this repository. Please download it from the Kaggle link above and place the `data.csv` file in the project directory before running the code.

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

---

## 📋 Methodology

### 1. Data Understanding

* Loaded the dataset using Pandas.
* Displayed the first five records.
* Identified numerical features.
* Examined the target variable.
* Displayed dataset information and summary statistics.

### 2. Data Preprocessing

* Checked for missing values.
* Removed unnecessary columns (`id` and `Unnamed: 32`).
* Encoded the target variable:

  * Malignant (M) → **1**
  * Benign (B) → **0**
* Standardized features using **StandardScaler**.
* Split the dataset into:

  * **80% Training Data**
  * **20% Testing Data**

### 3. Model Development

* Implemented the **K-Nearest Neighbors (KNN)** algorithm.
* Used **K = 5**.
* Trained the model using the training dataset.
* Predicted class labels for the testing dataset.

### 4. Model Evaluation

The model was evaluated using:

* Accuracy Score
* Precision
* Recall
* F1-Score
* Confusion Matrix
* Classification Report

---

## 📊 Results

| Metric    | Score   |
| --------- | ------- |
| Accuracy  | **95%** |
| Precision | **93%** |
| Recall    | **93%** |
| F1-Score  | **93%** |

The KNN classifier achieved excellent performance, correctly classifying the majority of breast tumor samples.

---

## 📈 Visualizations

The project includes:

* Diagnosis Distribution Plot
* Confusion Matrix Heatmap

These visualizations help understand the dataset distribution and evaluate the classifier's performance.

---

## 📁 Project Structure

```text
Breast-Cancer-Classification-KNN/
│
├── Assignment-4.py
├── README.md
├── requirements.txt
├── .gitignore
└── data.csv (Download from Kaggle)
```

---

## ▶️ How to Run

### Clone the Repository

```bash
git clone https://github.com/chouhanshaktiraj-netizen/Breast-Cancer-Classification-KNN.git
```

### Navigate to the Project

```bash
cd Breast-Cancer-Classification-KNN
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Project

```bash
python Assignment-4.py
```

---

## 💡 Key Learnings

* Importance of feature scaling for distance-based algorithms.
* Working with real-world healthcare datasets.
* Implementing the K-Nearest Neighbors algorithm.
* Evaluating classification models using multiple metrics.
* Visualizing model performance with a confusion matrix.

---

## ⚠️ Limitations

* KNN becomes computationally expensive for large datasets because it computes distances to all training samples during prediction.
* The algorithm is sensitive to the choice of **K** and the feature scaling method.

---

## 🚀 Future Improvements

* Tune the value of **K** using Cross Validation.
* Compare KNN with other classifiers such as Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM).
* Perform feature selection to improve efficiency and model performance.

---

## 👨‍💻 Author

**Shaktiraj Singh Chouhan**

Integrated M.Tech in Artificial Intelligence

VIT Bhopal University

GitHub: https://github.com/chouhanshaktiraj-netizen

---

## ⭐ If you found this project useful, consider giving it a star!
