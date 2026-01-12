import streamlit as st
import pickle
import pandas as pd
from PIL import Image
from fpdf import FPDF
import os
from datetime import datetime
from database import create_table, save_prediction

# ======================================================
# PAGE CONFIG (MUST BE FIRST)
# ======================================================
st.set_page_config(
    page_title="AI Liver Health Screening",
    page_icon="🏥",
    layout="centered"
)

# ======================================================
# GLOBAL STYLES (MOBILE FRIENDLY)
# ======================================================
st.markdown("""
<style>
.stButton > button {
    width: 100%;
    height: 3.2em;
    font-size: 1.05rem;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ======================================================
# INIT DATABASE
# ======================================================
create_table()

# ======================================================
# PDF GENERATION
# ======================================================
def generate_pdf_report(age, gender, prediction, probability,
                        total_bilirubin, sgpt, sgot, albumin):

    pdf = FPDF()
    pdf.add_page()

    pdf.add_font("DejaVu", "", "dejavu-sans/DejaVuSans.ttf", uni=True)
    pdf.set_font("DejaVu", "", 12)

    os.makedirs("reports", exist_ok=True)
    file_path = f"reports/liver_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

    pdf.set_font("DejaVu", "", 16)
    pdf.cell(0, 10, "Liver Health Prediction Report", ln=True, align="C")
    pdf.ln(8)

    pdf.set_font("DejaVu", "", 10)
    pdf.cell(
        0, 8,
        f"Generated on: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
        ln=True, align="C"
    )
    pdf.ln(10)

    pdf.set_font("DejaVu", "", 12)
    pdf.cell(0, 8, f"Age: {age}", ln=True)
    pdf.cell(0, 8, f"Gender: {gender}", ln=True)
    pdf.ln(5)

    pdf.cell(0, 8, f"Total Bilirubin: {total_bilirubin}", ln=True)
    pdf.cell(0, 8, f"SGPT (ALT): {sgpt}", ln=True)
    pdf.cell(0, 8, f"SGOT (AST): {sgot}", ln=True)
    pdf.cell(0, 8, f"Albumin: {albumin}", ln=True)
    pdf.ln(5)

    result = (
        "High Risk of Liver Disease"
        if prediction == 1
        else "Low Risk – Liver Appears Healthy"
    )

    pdf.multi_cell(
        0, 8,
        f"Result: {result}\nPrediction Confidence: {probability:.2f}%"
    )

    pdf.ln(5)
    pdf.set_font("DejaVu", "", 10)
    pdf.multi_cell(
        0, 7,
        "Disclaimer:\n"
        "This report is generated using a machine learning model and is intended "
        "for screening support only. It should not be considered a medical diagnosis. "
        "Please consult a qualified healthcare professional."
    )

    pdf.output(file_path)
    return file_path

# ======================================================
# HEADER / INTRO
# ======================================================
st.image("Image/banner.jpg", use_container_width=True)

st.title("AI Liver Health Screening")
st.caption(
    "An AI-based preliminary screening tool using routine blood test parameters. "
    "This application supports early risk identification and does not replace medical advice."
)

st.divider()

# ======================================================
# INPUT FORM (MOBILE-FIRST)
# ======================================================
with st.form("prediction_form"):
    st.subheader("Patient Information")
    age = st.number_input("Age", 1, 100, 30)
    gender = st.selectbox("Gender", ["Male", "Female"])

    st.subheader("Liver Function Tests")
    total_bilirubin = st.number_input("Total Bilirubin (mg/dL)", format="%.1f")
    sgpt = st.number_input("SGPT / ALT (U/L)")
    sgot = st.number_input("SGOT / AST (U/L)")
    albumin = st.number_input("Albumin (g/dL)", format="%.1f")

    st.divider()
    submit = st.form_submit_button("Analyze Liver Health")

# ======================================================
# PREDICTION LOGIC
# ======================================================
if submit:
    try:
        model = pickle.load(open("models/liver_model.pkl", "rb"))
        encoder = pickle.load(open("models/gender_encoder.pkl", "rb"))
        feature_names = pickle.load(open("models/feature_names.pkl", "rb"))

        gender_num = encoder.transform([gender])[0]

        input_df = pd.DataFrame([{
            "Age": age,
            "Gender": gender_num,
            "Total_Bilirubin": total_bilirubin,
            "Alamine_Aminotransferase": sgpt,
            "Aspartate_Aminotransferase": sgot,
            "Albumin": albumin
        }], columns=feature_names)

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1] * 100

        st.divider()
        st.subheader("Screening Result")

        if prediction == 1:
            st.error("High Risk of Liver Disease Detected")
            st.caption(f"Prediction confidence: {probability:.1f}%")
            st.image("Image/disease.png", use_container_width=True)

            with st.expander("Lifestyle & Care Guidance"):
                st.markdown("""
- Avoid alcohol and smoking  
- Maintain a balanced diet  
- Stay well hydrated  
- Engage in regular light exercise  
- Consult a healthcare professional  
""")
        else:
            st.success("Low Risk – Liver Appears Healthy")
            st.caption(f"Prediction confidence: {probability:.1f}%")
            st.image("Image/healthy.png", use_container_width=True)
            st.info("Maintain healthy habits and schedule routine checkups.")

        # ======================================================
        # SAVE TO DATABASE
        # ======================================================
        save_prediction(
            age, gender, total_bilirubin,
            sgpt, sgot, albumin,
            prediction, probability
        )

        # ======================================================
        # PDF DOWNLOAD
        # ======================================================
        st.divider()
        st.subheader("Medical Report")

        pdf_path = generate_pdf_report(
            age, gender, prediction, probability,
            total_bilirubin, sgpt, sgot, albumin
        )

        with open(pdf_path, "rb") as f:
            st.download_button(
                "Download PDF Report",
                f,
                file_name="Liver_Health_Report.pdf",
                mime="application/pdf"
            )

    except FileNotFoundError:
        st.warning("Please run train_model.py first.")

# ======================================================
# ADMIN / HISTORY (SIDEBAR)
# ======================================================
st.sidebar.header("Admin Panel")

if st.sidebar.checkbox("Show Saved Predictions"):
    import sqlite3
    conn = sqlite3.connect("liver_predictions.db")
    df = pd.read_sql("SELECT * FROM predictions ORDER BY id DESC", conn)
    conn.close()
    st.dataframe(df)
