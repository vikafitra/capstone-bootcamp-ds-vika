# import libraries
import streamlit as st
import pandas as pd
import pickle
from PIL import Image
import numpy as np

# import model iris
with open('model/generate_iris.pkl', 'rb') as file:
    loaded_model_iris = pickle.load(file)

# import model heart disease
with open('model/model.pkl', 'rb') as file:
    loaded_model_heart = pickle.load(file)

# set page config
st.set_page_config(page_title="Capstone Project", layout="wide", page_icon=":bar_chart:", initial_sidebar_state="auto")

add_selectitem = st.sidebar.selectbox("Menu", ("Home", "Heart Disease Prediction", "Iris Flower Classification", "About"))

def header():
    # header
    st.write("# Capstone Project")

def about_page():
    st.subheader("About")
    st.write("This application is developed as part of the Capstone Project for the Data Science bootcamp.")
    st.write("It includes two prediction models: Heart Disease Prediction and Iris Flower Classification.")
    st.write("The Heart Disease Prediction model uses a Random Forest Classifier, while the Iris Flower Classification model uses a Support Vector Classifier.")

def iris_page():
    st.sidebar.divider()
    st.sidebar.write("Enter the features:")

    # Input fields for Iris features
    sepal_length = st.sidebar.number_input(
        "Sepal Length (cm)",
        min_value=0.0, max_value=10.0, value=5.0
    )

    sepal_width = st.sidebar.number_input(
        "Sepal Width (cm)",
        min_value=0.0, max_value=10.0, value=3.5
    )

    petal_length = st.sidebar.number_input(
        "Petal Length (cm)",
        min_value=0.0, max_value=10.0, value=1.5
    )

    petal_width = st.sidebar.number_input(
        "Petal Width (cm)",
        min_value=0.0, max_value=10.0, value=0.2
    )

    if st.sidebar.button("Predict"):
        input_data = np.array([[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]])

        prediction = loaded_model_iris.predict(input_data)

        show_iris_result(prediction[0])
   
@st.dialog("Iris Species Classification Result")
def show_iris_result(result):
    if result == 0:
        st.success("Iris Setosa")
        st.write("The predicted species is Iris Setosa.")

    elif result == 1:
        st.info("Iris Versicolor")
        st.write("The predicted species is Iris Versicolor.")

    else:
        st.warning("Iris Virginica")
        st.write("The predicted species is Iris Virginica.")

    if st.button("Close"):
        st.rerun()

def heart_disease_page():
    st.sidebar.divider()
    st.sidebar.write("Enter the features:") 

    # Input features
    cp_options = {
        'Typical angina': 0,
        'Atypical angina': 1,
        'Non-anginal pain': 2,
        'Asymptomatic': 3
    }

    cp_label = st.sidebar.selectbox(
        "Chest Pain Type",
        options=list(cp_options.keys())
    )
    cp = cp_options[cp_label]

    thalach = st.sidebar.slider(
        "Maximum Heart Rate Achieved",
        min_value=88,
        max_value=202,
        value=150
    )

    slope_options = {
        'Downsloping': 0,
        'Flat': 1,
        'Upsloping': 2
    }

    slope_label = st.sidebar.selectbox(
        "Slope of the Peak Exercise ST Segment",
        options=list(slope_options.keys())
    )
    slope = slope_options[slope_label]

    oldpeak = st.sidebar.slider(
        "ST Depression Induced by Exercise Relative to Rest",
        min_value=0.0,
        max_value=4.0,
        value=1.0,
        step=0.1
    )

    exang_options = {'Yes': 1, 'No': 0}

    exang_label = st.sidebar.selectbox(
        "Exercise Induced Angina",
        options=list(exang_options.keys())
    )
    exang = exang_options[exang_label]

    ca = st.sidebar.slider(
        "Number of Major Vessels Colored by Fluoroscopy",
        min_value=0, max_value=3, value=0
    )

    thal_options = {
        'Normal': 1,
        'Fixed defect': 2,
        'Reversable defect': 3
    }

    thal_label = st.sidebar.selectbox(
        "Thalassemia",
        options=list(thal_options.keys())
    )
    thal = thal_options[thal_label]

    sex_options = {'Male': 1, 'Female': 0}

    sex_label = st.sidebar.selectbox(
        "Sex",
        options=list(sex_options.keys())
    )
    sex = sex_options[sex_label]

    age = st.sidebar.number_input(
        "Age",
        min_value=29,
        max_value=77,
        value=50
    )

    # Prediction
    if st.sidebar.button("Predict"):
        input_data = pd.DataFrame(
            [[cp, thalach, slope, oldpeak, exang, ca, thal, sex, age]],
            columns=['cp', 'thalach', 'slope', 'oldpeak', 'exang', 'ca', 'thal', 'sex', 'age']
        )

        prediction = loaded_model_heart.predict(input_data)

        show_result(prediction[0])

@st.dialog("Heart Disease Prediction Result")
def show_result(result):
    if result == 1:
        st.error("⚠️ Presence of Heart Disease")
        st.write(
            "The model predicts a potential presence "
            "of heart disease."
        )
    else:
        st.success("✅ No Heart Disease")
        st.write(
            "The model predicts no heart disease."
        )

    st.warning(
        "This prediction is for educational purposes "
        "only and is not a medical diagnosis."
    )

    if st.button("Close"):
        st.rerun()

if add_selectitem == "Home":
    header()
    st.write("Welcome to the Capstone Project Application.")
    st.write("Use the sidebar to navigate between different prediction models.")
elif add_selectitem == "About":
    header()
    about_page()
elif add_selectitem == "Iris Flower Classification":
    st.write("# Iris Flower Classification")
    st.image("images/iris.JPG", width=500)
    st.info("Enter the features in the sidebar, then click **Predict** to see the result.")

    # Test Cases
    st.subheader("Test Case 1: Iris Setosa")
    st.write("- Sepal Length: 5.1 cm  | Sepal Width: 3.5 cm   | Petal Length: 1.4 cm  | Petal Width: 0.2 cm")
    st.subheader("Test Case 2: Iris Versicolor")
    st.write("- Sepal Length: 7.0 cm  | Sepal Width: 3.2 cm   | Petal Length: 4.7 cm  | Petal Width: 1.4 cm")
    st.subheader("Test Case 3: Iris Virginica")
    st.write("- Sepal Length: 6.3 cm  | Sepal Width: 3.3 cm   | Petal Length: 6.0 cm  | Petal Width: 2.5 cm")
    
    iris_page()

elif add_selectitem == "Heart Disease Prediction":
    st.write("# Heart Disease Prediction")
    st.image("images/heart-disease.jpg", width=500)
    st.info("Enter the features in the sidebar, then click **Predict** to see the result.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Test Case 1:")
        st.subheader("No Heart Disease")

        st.write("""
        - Chest Pain Type: Typical angina
        - Maximum Heart Rate: 132
        - Slope: Flat
        - Oldpeak: 2.4
        - Exercise Induced Angina: Yes
        - Number of Major Vessels: 2
        - Thalassemia: Reversable defect
        - Sex: Male
        - Age: 60
        """)

    with col2:
        st.subheader("Test Case 2:")
        st.subheader("Heart Disease")

        st.write("""
        - Chest Pain Type: Typical angina
        - Maximum Heart Rate: 125
        - Slope: Flat
        - Oldpeak: 1.6
        - Exercise Induced Angina: No
        - Number of Major Vessels: 0
        - Thalassemia: Fixed defect
        - Sex: Female
        - Age: 71
        """)

    st.caption(
        "Note: These examples are taken from the dataset."
    )

    heart_disease_page()    

