# Customer-churn-prediction-project\

Hey! This is my machine learning project for predicting customer churn using the classic IBM Telco Dataset. I built a machine learning pipeline using scikit-learn to preprocess the data and train a RandomForestClassifier. Then, I built a neat web app dashboard with Streamlit so you can test individual customer profiles in real-time.

🛠️ Tech Stack I Used
Data Wrangling: pandas, numpy

Machine Learning: scikit-learn

Data Visualization: matplotlib, seaborn (used during my initial EDA testing)

Web App Interface: streamlit

Model Exporting: pickle

📁 Project Structure & Files
The project is split into two clean parts:

train.py — This script loads the raw CSV data, fixes data types, cleans missing values, trains the Random Forest model, and saves the trained model objects.

app.py — The UI script that loads the saved model artifacts and launches the interactive Streamlit dashboard.
