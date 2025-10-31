import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ------------------ SIMPLE DATASET ------------------
data = {
    'symptoms': [
        'headache fever', 'sneezing runny nose', 'cough fever fatigue',
        'chest pain shortness of breath', 'stomach pain nausea vomiting',
        'body ache sore throat', 'itchy eyes sneezing', 'fatigue sadness stress'
    ],
    'disease': [
        'Migraine', 'Common Cold', 'Flu', 'Heart Disease', 'Food Poisoning',
        'Viral Infection', 'Allergy', 'Depression'
    ]
}

df = pd.DataFrame(data)

# ------------------ TRAIN SIMPLE MODEL ------------------
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['symptoms'])
y = df['disease']
model = MultinomialNB()
model.fit(X, y)

# ------------------ STREAMLIT UI ------------------
st.set_page_config(page_title="HealthAI - Simple Healthcare Assistant", layout="wide")

st.title("🩺 HealthAI: Intelligent Healthcare Assistant")
tab1, tab2, tab3 = st.tabs(["Disease Prediction", "Treatment Plan", "Analytics Dashboard"])

# ------------------ TAB 1: DISEASE PREDICTION ------------------
with tab1:
    st.header("🔍 Disease Prediction")
    user_input = st.text_input("Enter your symptoms (e.g., headache, fever, fatigue):")

    if st.button("Predict Disease"):
        if user_input.strip() == "":
            st.warning("Please enter symptoms to continue.")
        else:
            input_vec = vectorizer.transform([user_input])
            pred = model.predict(input_vec)[0]
            st.success(f"🧠 Predicted Disease: **{pred}**")

            # Possible causes
            causes = {
                "Migraine": "Stress, lack of sleep, dehydration.",
                "Common Cold": "Viral infection, low immunity, cold weather.",
                "Flu": "Influenza virus, body weakness.",
                "Heart Disease": "High BP, cholesterol, lack of exercise.",
                "Food Poisoning": "Contaminated food or water.",
                "Viral Infection": "Seasonal viral exposure.",
                "Allergy": "Dust, pollen, pet dander.",
                "Depression": "Stress, hormonal imbalance, lack of sleep."
            }
            st.info(f"💡 Possible Causes: {causes.get(pred, 'Unknown')}")

# ------------------ TAB 2: TREATMENT PLAN ------------------
with tab2:
    st.header("💊 Treatment Plan & Home Remedies")

    condition = st.text_input("Enter your diagnosed condition (e.g., Migraine, Cold):")

    if st.button("Generate Treatment Plan"):
        if condition.strip() == "":
            st.warning("Please enter a condition name.")
        else:
            st.subheader(f"🩹 Suggested Treatment for {condition.capitalize()}")

            condition_lower = condition.lower()

            if "migraine" in condition_lower:
                st.write("""
                - 💧 Stay hydrated  
                - 🛌 Rest in a dark, quiet room  
                - 💊 Take over-the-counter pain relievers  
                - 🩺 Consult a neurologist if frequent  
                """)
            elif "cold" in condition_lower:
                st.write("""
                - 🍵 Drink warm fluids  
                - 😴 Get plenty of rest  
                - 💊 Take antihistamines if needed  
                - 🩺 Visit a doctor if it lasts over a week  
                """)
            elif "heart" in condition_lower:
                st.write("""
                - 🫀 Regular exercise and low-fat diet  
                - 🚭 Avoid smoking and alcohol  
                - 💊 Take prescribed BP and cholesterol medications  
                - 🩺 Regular cardiologist consultation  
                """)
            else:
                st.write("""
                - 🩺 Maintain healthy diet and hydration  
                - 💤 Get enough sleep  
                - 👨‍⚕️ Consult your physician for accurate treatment  
                """)

# ------------------ TAB 3: ANALYTICS DASHBOARD ------------------
with tab3:
    st.header("📊 Health Analytics Dashboard")
    st.write("Enter your recent health metrics to visualize trends:")

    bp = st.number_input("Enter Blood Pressure (systolic)", min_value=80, max_value=200, value=120)
    hr = st.number_input("Enter Heart Rate (bpm)", min_value=40, max_value=180, value=75)
    glucose = st.number_input("Enter Blood Glucose Level (mg/dL)", min_value=50, max_value=400, value=100)

    if st.button("Show Health Analysis"):
        health_data = pd.DataFrame({
            'Metric': ['Blood Pressure', 'Heart Rate', 'Blood Glucose'],
            'Value': [bp, hr, glucose]
        })

        st.bar_chart(health_data.set_index('Metric'))

        st.subheader("🩸 Health Insights:")
        if bp > 140:
            st.warning("⚠️ High blood pressure detected. Limit salt and consult a doctor.")
        if hr > 100:
            st.warning("⚠️ High heart rate. Try relaxation or hydration.")
        if glucose > 140:
            st.warning("⚠️ High glucose level. Check your diet and test for diabetes.")
        if bp < 100 and hr < 60:
            st.warning("⚠️ Low BP or HR. Consider hydration and nutrition.")
        else:
            st.success("✅ Your vitals seem within normal range!")

st.caption("Built with ❤️ using Streamlit & Machine Learning")
