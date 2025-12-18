# Diet Type Prediction (Food Choices Dataset)

## Project Description
This project is a machine learning application that predicts a student's current diet type based on lifestyle, nutrition, and behavioral factors.

The project uses an open dataset of food choices from college students and demonstrates a complete ML pipeline:
- data loading and preprocessing
- model training and evaluation
- saving the trained model
- deploying the model via a web interface using Streamlit

## Dataset
**Food Choices and Preferences of College Students**  
Source: Kaggle  
https://www.kaggle.com/datasets/borapajo/food-choices

The dataset contains survey responses from students about:
- GPA
- eating habits
- physical activity
- nutrition choices

Target variable:
- `diet_current_coded` (categorical diet type)

## Project Structure

```text
food-diet-prediction/
├── Analysis_and_training.ipynb   # Data analysis and model training
├── app.py                        # Streamlit web application
├── food_coded.csv                # Dataset
├── model.pkl                     # Trained ML model
├── defaults.json                 # Default input values for UI
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
