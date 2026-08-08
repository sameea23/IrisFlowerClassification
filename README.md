# Iris Flower Classification System

A machine learning application that classifies Iris flowers into **Setosa, Versicolor, or Virginica** using a K-Nearest Neighbors (KNN) classifier.

## Features

- UCI Iris Flower dataset (3 Species)
- Exploratory data analysis
- Comparison of multiple models
- KNN classification
- Comparison with Scaling results
- 5-fold stratified cross-validation
- Hyperparameter validation
- Interactive Streamlit interface
- Prediction probabilities

## Model

- **Algorithm:** K-Nearest Neighbors
- **Neighbors:** 5
- **Distance:** Euclidean
- **Weights:** Uniform
- **Scaling:** Not used
- **CV Accuracy:** ~97.5% (through 5 fold cross validation)

## Project Structure

```text
IrisClassificationSystem/
├── images
├── app.py
├── iris_kn_model.pkl
├── iris.data
├── IrisFlowerClassification.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Run Locally

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Input Features

The model uses four measurements:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

## Classes

The classifier predicts one of three Iris species:

- Iris-setosa
- Iris-versicolor
- Iris-virginica

## Tech Stack

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib

## Streamlit 

![Iris Classifier](images/Streamlit1.png)
![Iris Classifier](images/Streamlit2.png)
 ---
Build as a part of "Arch Technologies ML Internship"