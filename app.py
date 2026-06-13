import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
from io import BytesIO

# ─────────────────────────────────────────
# Page config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Employee Retention Predictor",
    page_icon="🧠",
    layout="wide"
)

# ─────────────────────────────────────────
# Load model artifacts
# ─────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model      = joblib.load("model.pkl")
    scaler     = joblib.load("scaler.pkl")
    train_cols = joblib.load("train_cols.pkl")
    return model, scaler, train_cols

model, scaler, train_cols = load_artifacts()

# ─────────────────────────────────────────
# Helper — clean column names (same as notebook)
# ─────────────────────────────────────────
def clean_col_names(df):
    df.columns = [re.sub(r'[^A-Za-z0-9_]', '_', col) for col in df.columns]
    return df

# ─────────────────────────────────────────
# Helper — preprocess a dataframe
# ─────────────────────────────────────────
def preprocess(df):
    # Drop useless columns if present
    df = df.drop(columns=[c for c in ['enrollee_id', 'city', 'target'] if c in df.columns])

    # Fill missing categoricals with mode
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Log transform training_hours
    if 'training_hours' in df.columns:
        df['training_hours'] = np.log1p(df['training_hours'])

    # Label encode binary columns
    binary_map = {
        'gender': {'Male': 0, 'Female': 1, 'Other': 2},
        'relevent_experience': {'Has relevent experience': 1, 'No relevent experience': 0},
        'enrolled_university': {'no_enrollment': 0, 'Full time course': 1, 'Part time course': 2}
    }
    for col, mapping in binary_map.items():
        if col in df.columns:
            df[col] = df[col].map(mapping).fillna(0).astype(int)

    # One hot encode multi-category columns
    multi_cols = ['education_level', 'major_discipline',
                  'experience', 'company_size',
                  'company_type', 'last_new_job']
    multi_cols = [c for c in multi_cols if c in df.columns]
    df = pd.get_dummies(df, columns=multi_cols)

    # Clean column names
    df = clean_col_names(df)

    # Scale numerical columns
    num_cols = [c for c in ['city_development_index', 'training_hours'] if c in df.columns]
    df[num_cols] = scaler.transform(df[num_cols])

    # Align to train columns
    for col in train_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[train_cols]

    return df

# ─────────────────────────────────────────
# Sidebar navigation
# ─────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "👤 Single Prediction", "📂 Bulk Prediction"])

st.sidebar.markdown("---")
st.sidebar.markdown("**Model:** LightGBM")
st.sidebar.markdown("**ROC-AUC:** 0.7959")

# ─────────────────────────────────────────
# HOME PAGE
# ─────────────────────────────────────────
if page == "🏠 Home":
    st.title("🧠 Employee Retention Predictor")
    st.markdown("### Predict whether a data scientist is likely to look for a job change")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**👤 Single Prediction**\n\nFill in a form with one employee's details and get an instant prediction.")
    with col2:
        st.success("**📂 Bulk Prediction**\n\nUpload a CSV file with multiple employees and download predictions.")
    with col3:
        st.warning("**🏆 Best Model**\n\nLightGBM with ROC-AUC of 0.7959 selected after comparing 4 ML algorithms.")

    st.markdown("---")
    st.markdown("#### How to use this app")
    st.markdown("""
    1. Use the **sidebar** to navigate between pages
    2. For a **single employee** → go to Single Prediction, fill the form, click Predict
    3. For **multiple employees** → go to Bulk Prediction, upload a CSV, download results
    """)

    st.markdown("---")
    st.markdown("#### Key Insights from EDA")
    st.markdown("""
    - Employees from **less developed cities** are significantly more likely to seek job changes
    - **Company type and size** are strong indicators of job change likelihood
    - **Training hours** alone is a weak predictor
    - Class imbalance (75/25) was handled using **SMOTE**
    """)

# ─────────────────────────────────────────
# SINGLE PREDICTION PAGE
# ─────────────────────────────────────────
elif page == "👤 Single Prediction":
    st.title("👤 Single Employee Prediction")
    st.markdown("Fill in the employee details below and click **Predict**.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        city_development_index = st.slider(
            "City Development Index", 
            min_value=0.45, max_value=1.0, value=0.90, step=0.01,
            help="Higher = more developed city"
        )
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        relevent_experience = st.selectbox(
            "Relevant Experience",
            ["Has relevent experience", "No relevent experience"]
        )
        enrolled_university = st.selectbox(
            "Enrolled in University",
            ["no_enrollment", "Full time course", "Part time course"]
        )

    with col2:
        education_level = st.selectbox(
            "Education Level",
            ["Graduate", "Masters", "High School", "Phd", "Primary School"]
        )
        major_discipline = st.selectbox(
            "Major Discipline",
            ["STEM", "Business Degree", "Arts", "Humanities", "No Major", "Other"]
        )
        experience = st.selectbox(
            "Years of Experience",
            ['<1', '1', '2', '3', '4', '5', '6', '7', '8', '9',
             '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '>20']
        )

    with col3:
        company_size = st.selectbox(
            "Company Size",
            ["<10", "10/49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"]
        )
        company_type = st.selectbox(
            "Company Type",
            ["Pvt Ltd", "Funded Startup", "Early Stage Startup",
             "Public Sector", "NGO", "Other"]
        )
        last_new_job = st.selectbox(
            "Years Since Last Job Change",
            ["never", "1", "2", "3", "4", ">4"]
        )
        training_hours = st.number_input(
            "Training Hours Completed",
            min_value=1, max_value=336, value=50
        )

    st.markdown("---")

    if st.button("🔮 Predict", use_container_width=True):
        # Build input dataframe
        input_data = pd.DataFrame([{
            'city_development_index': city_development_index,
            'gender': gender,
            'relevent_experience': relevent_experience,
            'enrolled_university': enrolled_university,
            'education_level': education_level,
            'major_discipline': major_discipline,
            'experience': experience,
            'company_size': company_size,
            'company_type': company_type,
            'last_new_job': last_new_job,
            'training_hours': training_hours
        }])

        # Preprocess and predict
        processed = preprocess(input_data)
        prediction = model.predict(processed)[0]
        probability = model.predict_proba(processed)[0][1]

        st.markdown("---")
        st.markdown("### Prediction Result")

        col_a, col_b = st.columns(2)

        with col_a:
            if prediction == 1:
                st.error(f"### 🚨 Looking for Job Change")
                st.markdown(f"This employee is **likely seeking a new job**.")
            else:
                st.success(f"### ✅ Not Looking for Job Change")
                st.markdown(f"This employee is **likely staying** with the company.")

        with col_b:
            st.metric(
                label="Job Change Probability",
                value=f"{probability * 100:.1f}%"
            )
            # Risk level
            if probability >= 0.70:
                st.error("🔴 High Risk — Immediate retention action recommended")
            elif probability >= 0.50:
                st.warning("🟡 Medium Risk — Monitor closely")
            else:
                st.success("🟢 Low Risk — Employee likely to stay")

# ─────────────────────────────────────────
# BULK PREDICTION PAGE
# ─────────────────────────────────────────
elif page == "📂 Bulk Prediction":
    st.title("📂 Bulk Prediction")
    st.markdown("Upload a CSV file with multiple employees to get predictions for all of them.")
    st.markdown("---")

    # Show expected columns
    with st.expander("📋 Expected CSV columns"):
        st.markdown("""
        Your CSV should have these columns (same as `aug_test.csv`):
        
        `city_development_index`, `gender`, `relevent_experience`,
        `enrolled_university`, `education_level`, `major_discipline`,
        `experience`, `company_size`, `company_type`, 
        `last_new_job`, `training_hours`
        
        `enrollee_id` and `city` are optional — they won't affect predictions.
        """)

    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)

        st.markdown(f"**Uploaded file:** {uploaded_file.name} — {len(raw_df)} rows")
        st.dataframe(raw_df.head(), use_container_width=True)

        if st.button("🔮 Run Bulk Predictions", use_container_width=True):
            with st.spinner("Processing and predicting..."):

                # Keep enrollee_id if present
                id_col = raw_df['enrollee_id'] if 'enrollee_id' in raw_df.columns else pd.Series(range(len(raw_df)), name='enrollee_id')

                # Preprocess
                processed = preprocess(raw_df.copy())

                # Predict
                predictions     = model.predict(processed)
                probabilities   = model.predict_proba(processed)[:, 1]

                # Build results dataframe
                results = pd.DataFrame({
                    'enrollee_id':            id_col.values,
                    'predicted_target':       predictions,
                    'job_change_probability': np.round(probabilities, 4),
                    'risk_level':             pd.cut(
                        probabilities,
                        bins=[0, 0.50, 0.70, 1.0],
                        labels=['🟢 Low', '🟡 Medium', '🔴 High']
                    )
                })

            st.markdown("---")
            st.markdown("### Results")

            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Employees", len(results))
            col2.metric("Predicted Looking", int(predictions.sum()))
            col3.metric("Predicted Staying", int((predictions == 0).sum()))
            col4.metric("Avg Job Change Probability", f"{probabilities.mean()*100:.1f}%")

            st.markdown("---")
            st.dataframe(results, use_container_width=True)

            # Download button
            csv_buffer = BytesIO()
            results.to_csv(csv_buffer, index=False)
            st.download_button(
                label="⬇️ Download Predictions as CSV",
                data=csv_buffer.getvalue(),
                file_name="job_change_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )