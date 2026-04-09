import streamlit as st
from chatbot import chatbot_response
from risk_predictor import predict_risk
from knowledge_base import knowledge_base
st.set_page_config(page_title="AI Lifestyle Disease Advisor")

tab1, tab2 = st.tabs(["🩺 Disease Prediction", "💬 AI Health Chatbot"])
with tab1:

    st.header("🩺 AI Lifestyle Disease Prediction & Health Advisor")

    st.write("Enter your lifestyle information to check disease risk.")

    # User inputs
    age = st.number_input("Age",20,80)
    gender = st.selectbox("Gender", ["Male", "Female"])
    bmi = st.number_input("BMI",15,40)
    glucose = st.number_input("Glucose Level",70,200)
    bp = st.number_input("Blood Pressure",60,180)
    cholesterol = st.number_input("Cholesterol",100,300)
    physical_activity = st.slider("Physical Activity Level",0,10)
    smoking = st.selectbox("Smoking", ["Yes", "No"])
    alcohol = st.selectbox("Alcohol Consumption", ["Yes", "No"])

    sleep = st.slider("Sleep Hours",0,12)

    stress = st.slider("Stress Level",0,10)

    if st.button("Predict Disease Risk"):
        gender_val = 1 if gender == "Male" else 0
        smoking_val = 1 if smoking == "Yes" else 0
        alcohol_val = 1 if alcohol == "Yes" else 0
        input_data = {
            "age": age,
        "gender": gender_val,
        "bmi": bmi,
        "blood_pressure": bp,
        "cholesterol_level": cholesterol,
        "glucose_level": glucose,
        "physical_activity": physical_activity,
        "smoking_status": smoking_val,
        "alcohol_intake": alcohol_val,
        "sleep": sleep,
        "stress": stress
        }

        

        results,predicted_disease = predict_risk(input_data)

        st.subheader("Prediction Results")

        for disease,value in results.items():
            st.write(f"{disease} Risk Score : {round(value,2)}")

        st.subheader("Final Predicted Disease Risk")

        st.success(f"Highest Risk: {predicted_disease}")

        # -------- Chatbot Advice --------

        st.subheader("Health Advice Chatbot")

        advice = knowledge_base.get(predicted_disease, [])

        for tip in advice[:3]:
            st.write("•", tip)
with tab2:

    st.header("💬 AI Health Chatbot")

    st.write("Ask any health or lifestyle question.")

    user_query = st.text_input("Ask a health question")

    if st.button("Ask AI"):

        if user_query.strip() != "":

            response = chatbot_response(user_query)

            st.write("### AI Advice")
            st.write(response)