import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

# ================= USER DATABASE ================= #

USER_FILE = "data/users.csv"

if not os.path.exists(USER_FILE) or os.stat(USER_FILE).st_size == 0:
    pd.DataFrame(columns=["username", "password"]).to_csv(USER_FILE, index=False)

# ================= AUTH SYSTEM ================= #

def auth():

    st.title("🔐 Authentication")

    menu = st.radio("Select Option", ["Login", "Register"])

    users = pd.read_csv(USER_FILE)

    if menu == "Register":

        new_user = st.text_input("Create Username")
        new_pass = st.text_input("Create Password", type="password")

        if st.button("Register"):
            if new_user in users["username"].values:
                st.error("User already exists")
            else:
                new_data = pd.DataFrame([[new_user, new_pass]], columns=["username", "password"])
                users = pd.concat([users, new_data], ignore_index=True)
                users.to_csv(USER_FILE, index=False)
                st.success("Registered successfully! Now login.")

    elif menu == "Login":

        user = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login"):
            if ((users["username"] == user) & (users["password"] == password)).any():
                st.session_state["login"] = True
            else:
                st.error("Invalid credentials")

# ================= MAIN APP ================= #

def main_app():

    model = joblib.load("model/fraud_model.pkl")
    data = pd.read_csv("data/cleaned_data.csv")
    feature_columns = data.drop("fraud_reported", axis=1).columns

    st.title("🚗 Insurance Claim Fraud Detection System")

    menu = st.sidebar.selectbox("Menu", ["Single Prediction", "Batch Prediction", "Dashboard"])

    # ================= SINGLE PREDICTION ================= #

    if menu == "Single Prediction":

        st.subheader("📋 Enter Claim Details")

        col1, col2 = st.columns(2)

        with col1:
            age = st.selectbox("Age Group", ["Below 25", "25–35", "35–50", "Above 50"])
            claim_amount = st.selectbox("Claim Amount", ["Below ₹5000", "₹5000–₹20000", "₹20000–₹50000", "Above ₹50000"])
            report_time = st.selectbox("Report Time", ["Immediately", "Within 1 day", "Within 3 days", "After a week"])

        with col2:
            damage = st.selectbox("Damage Type", ["Vehicle damage", "Personal Injury", "Property damage"])
            insurance = st.selectbox("Insurance Awareness", ["Yes", "No"])
            exaggeration = st.selectbox("Exaggeration", ["Yes", "No", "Not sure"])
            fraud_common = st.selectbox("Fraud Frequency", ["Very common", "Sometimes", "Rare"])

        # Mapping
        age_map = {"Below 25":20, "25–35":30, "35–50":45, "Above 50":60}
        claim_map = {"Below ₹5000":3000, "₹5000–₹20000":10000, "₹20000–₹50000":30000, "Above ₹50000":60000}
        time_map = {"Immediately":0, "Within 1 day":1, "Within 3 days":3, "After a week":7}

        if st.button("🔍 Analyze Claim"):

            input_dict = {col: 0 for col in feature_columns}

            input_dict["age_group"] = age_map[age]
            input_dict["claim_amount"] = claim_map[claim_amount]
            input_dict["report_time"] = time_map[report_time]

            for col in feature_columns:
                if damage in col:
                    input_dict[col] = 1
                if insurance in col:
                    input_dict[col] = 1
                if exaggeration in col:
                    input_dict[col] = 1
                if fraud_common in col:
                    input_dict[col] = 1

            input_df = pd.DataFrame([input_dict])

            pred = model.predict(input_df)[0]
            prob = model.predict_proba(input_df)[0]

            fraud_prob = round(prob[1]*100, 2)
            genuine_prob = round(prob[0]*100, 2)

            st.markdown("---")
            st.subheader("📊 Prediction Result")

            if pred == 1:
                st.error(f"⚠ Suspicious Claim\n\nFraud Probability: {fraud_prob}%")
            else:
                st.success(f"✅ Genuine Claim\n\nGenuine Probability: {genuine_prob}%")

            # Progress bar
            st.write("### Risk Level")
            st.progress(int(fraud_prob))

            if fraud_prob < 30:
                st.success("🟢 Low Risk")
            elif fraud_prob < 70:
                st.warning("🟡 Medium Risk")
            else:
                st.error("🔴 High Risk")

    # ================= BATCH PREDICTION ================= #

    elif menu == "Batch Prediction":

        st.subheader("📂 Upload CSV File")

        file = st.file_uploader("Upload CSV", type=["csv"])

        if file:
            try:
                try:
                    df = pd.read_csv(file, encoding="utf-8")
                except:
                    df = pd.read_csv(file, encoding="latin1")

                if df.empty:
                    st.error("Uploaded file is empty ❌")
                    return

            except Exception:
                st.error("Invalid file format ❌")
                return

            st.write("Preview:", df.head())

            required_cols = ["age_group", "claim_amount", "report_time", "damage_type", "insurance_awareness", "exaggeration", "fraud_common"]

            if not all(col in df.columns for col in required_cols):
                st.error("CSV format is incorrect ❌")
                st.write("Required columns:", required_cols)
                return

            df = pd.get_dummies(df)

            for col in feature_columns:
                if col not in df.columns:
                    df[col] = 0

            df = df[feature_columns]

            predictions = model.predict(df)
            probabilities = model.predict_proba(df)

            df["Prediction"] = predictions
            df["Fraud_Probability (%)"] = (probabilities[:,1]*100).round(2)

            st.write(df)

            df.to_csv("data/predictions.csv", index=False)

            st.success("✅ Results saved to data/predictions.csv")

    # ================= DASHBOARD ================= #

    elif menu == "Dashboard":

        st.subheader("📊 Data Insights")

        df = pd.read_csv("data/cleaned_data.csv")

        st.write("### Fraud vs Genuine")
        fig, ax = plt.subplots()
        df["fraud_reported"].value_counts().plot(kind="bar", ax=ax)
        ax.set_xlabel("0 = Genuine, 1 = Fraud")
        st.pyplot(fig)

        st.write("### Feature Correlation")
        fig2, ax2 = plt.subplots()
        cax = ax2.matshow(df.corr())
        fig2.colorbar(cax)
        st.pyplot(fig2)

# ================= APP FLOW ================= #

if "login" not in st.session_state:
    st.session_state["login"] = False

if not st.session_state["login"]:
    auth()
else:
    main_app()