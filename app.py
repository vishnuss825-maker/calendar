import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

st.title("ML Model Builder App 🚀")

# Upload dataset
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # Clean column names
    df.columns = df.columns.str.strip()

    st.subheader("Dataset Preview")
    st.write(df.head())

    st.write("Columns:", df.columns)

    # Select target column
    target = st.selectbox("Select Target Column", df.columns)

    # Handle missing values
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].mean(), inplace=True)

    # Encode categorical columns
    le = LabelEncoder()
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = le.fit_transform(df[col])

    # Split data
    X = df.drop(target, axis=1)
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train model
    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    st.success("Model trained successfully ✅")

    # Prediction UI
    st.subheader("Make Prediction")

    input_data = []
    for col in X.columns:
        val = st.number_input(f"Enter {col}", value=0.0)
        input_data.append(val)

    input_data = np.array([input_data])
    input_data = scaler.transform(input_data)

    if st.button("Predict"):
        prediction = model.predict(input_data)
        st.success(f"Prediction: {prediction[0]}")