# **Salary Prediction Model**

A machine learning project to predict the Expected\_CTC (Cost to Company) for new employees based on their professional profiles. This model helps ensure fair and data-driven salary offers, eliminating potential bias in the hiring process.

## **Project Overview**

This project demonstrates a complete end-to-end machine learning workflow for a regression problem. The script takes a raw dataset of candidate information, performs extensive cleaning and analysis, and builds two predictive models to estimate a fair salary.

The key stages of the project are:

* **Data Exploration (EDA)**: Initial analysis to understand the data's structure, identify missing values, and visualize distributions and correlations using plots like histograms, boxplots, and a heatmap.  
* **Data Cleaning**: Handles common real-world data issues, including:  
  * **Data Leakage**: Identifies and removes features that "cheat" by having an almost perfect correlation with the target variable (e.g., Current\_CTC).  
  * **Outlier Treatment**: Caps extreme numeric values at the 99th percentile to prevent them from skewing the model.  
* **Preprocessing Pipeline**: Uses scikit-learn's Pipeline and ColumnTransformer to create a robust and reproducible workflow for handling missing values (imputation), scaling numeric features, and encoding categorical features.  
* **Model Training**: Trains and evaluates two different regression models:  
  1. **Linear Regression** (as a baseline)  
  2. **Random Forest Regressor**  
* **Evaluation**: Compares the models based on their **R-squared (R²)** score to determine the best performer.

## **Final Results**

After running the complete pipeline, the models were evaluated on the unseen test set, yielding the following performance:

| Model | R-squared (R²) Score |
| :---- | :---- |
| Linear Regression | 0.86 |
| **Random Forest Regressor** | **0.90** |

The **Random Forest model** was the clear winner, successfully explaining approximately **90%** of the variance in expected salary. This makes it a highly effective and reliable tool for the business objective.

## **How to Use**

To run this project on your local machine, follow these steps:

1. **Clone the repository:**  
   git clone \[https://github.com/potlasrisharan/Salary-Prediction-Project.git\](https://github.com/potlasrisharan/Salary-Prediction-Project.git)  
   cd Salary-Prediction-Project

2. Install the required libraries:  
   Make sure you have a requirements.txt file, or install the libraries manually.  
   pip install pandas numpy matplotlib seaborn scikit-learn

3. Run the script:  
   Ensure the expected\_ctc.csv file is in the same directory as the script.  
   python CAPSTONE\_PROJECT.py

## **Libraries Used**

* **pandas** for data manipulation and analysis.  
* **numpy** for numerical operations.  
* **matplotlib** & **seaborn** for data visualization.  
* **scikit-learn** for machine learning tasks (preprocessing, modeling, and evaluation).