import pickle
from pathlib import Path

import numpy as np
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Heart Attack Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for medical theme with background
st.markdown("""
    <style>
    /* Main theme colors - Deep Blue Medical Theme */
    :root {
        --primary-color: #1e3a5f;
        --secondary-color: #2d5f8d;
        --accent-color: #4a90d9;
        --light-bg: #e8f0f7;
        --card-bg: rgba(30, 58, 95, 0.85);
        --text-light: #ffffff;
    }

    /* Main container with medical background */
    .main {
        background-image: linear-gradient(rgba(240, 245, 250, 0.88), rgba(235, 242, 250, 0.88)),
                          url('https://images.unsplash.com/photo-1538108149393-fbbd81895907?w=1920&q=80');
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }

    /* Fallback background if image doesn't load */
    .stApp {
        background: linear-gradient(135deg, #e8f0f7 0%, #d5e5f3 100%);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Header styling */
    .header-container {
        background: linear-gradient(135deg, rgba(45, 95, 141, 0.95) 0%, rgba(30, 58, 95, 0.95) 100%);
        padding: 2.5rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
        text-align: center;
        border: 2px solid rgba(74, 144, 217, 0.3);
        backdrop-filter: blur(10px);
    }

    .header-title {
        color: white;
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0;
        text-shadow: 2px 2px 8px rgba(0,0,0,0.3);
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 1rem;
    }

    .header-subtitle {
        color: #b8d4f1;
        font-size: 1.2rem;
        margin-top: 0.8rem;
        font-weight: 300;
        text-shadow: 1px 1px 3px rgba(0,0,0,0.2);
    }

    /* Info banner styling - Updated to match header */
    .info-banner {
        background: linear-gradient(135deg, rgba(45, 95, 141, 0.95) 0%, rgba(30, 58, 95, 0.95) 100%);
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        border: 2px solid rgba(74, 144, 217, 0.3);
        color: white;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.3);
        display: flex;
        align-items: center;
        gap: 1rem;
    }

    /* Card styling */
    .info-card {
        background: linear-gradient(135deg, rgba(70, 100, 140, 0.75) 0%, rgba(90, 120, 160, 0.7) 100%);
        padding: 1.8rem;
        border-radius: 15px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.2);
        margin-bottom: 1.5rem;
        border: 2px solid rgba(100, 140, 180, 0.4);
        backdrop-filter: blur(10px);
    }

    .info-card h4 {
        color: #1a1a2e;
        font-size: 1.3rem;
        margin-bottom: 1.2rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-weight: 700;
    }

    /* Labels styling */
    .stNumberInput label, .stSelectbox label {
        color: #1a1a2e !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
    }

    /* Input field styling */
    .stNumberInput > div > div > input {
        background: rgba(255, 255, 255, 0.9) !important;
        border: 2px solid rgba(74, 144, 217, 0.4) !important;
        border-radius: 10px !important;
        color: #1a1a2e !important;
        font-size: 1rem !important;
        padding: 0.6rem !important;
        backdrop-filter: blur(5px);
    }

    .stNumberInput > div > div > input:focus {
        border-color: #4a90d9 !important;
        box-shadow: 0 0 0 2px rgba(74, 144, 217, 0.3) !important;
    }

    /* Selectbox container */
    .stSelectbox > div > div {
        background: rgba(255, 255, 255, 0.95) !important;
        border: 2px solid rgba(74, 144, 217, 0.4) !important;
        border-radius: 10px !important;
        backdrop-filter: blur(5px);
    }

    .stSelectbox > div > div:focus {
        border-color: #4a90d9 !important;
        box-shadow: 0 0 0 2px rgba(74, 144, 217, 0.3) !important;
    }

    /* Selectbox selected value - MAIN FIX */
    .stSelectbox div[data-baseweb="select"] > div {
        background: transparent !important;
    }

    .stSelectbox div[data-baseweb="select"] > div > div {
        color: #000000 !important;
        font-weight: 600 !important;
    }

    /* Selectbox selected text */
    .stSelectbox div[data-baseweb="select"] span {
        color: #000000 !important;
        font-weight: 600 !important;
    }

    /* Selectbox placeholder and value */
    .stSelectbox [data-baseweb="select"] [class*="singleValue"] {
        color: #000000 !important;
    }

    /* Selectbox dropdown text color */
    .stSelectbox div[role="listbox"] div {
        color: #1a1a2e !important;
        background: white !important;
    }

    /* Selectbox dropdown options */
    .stSelectbox ul li {
        color: #1a1a2e !important;
    }

    /* Selectbox dropdown option hover */
    .stSelectbox div[role="option"]:hover {
        background-color: #e8f0f7 !important;
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #4a90d9 0%, #2d5f8d 100%);
        color: white;
        font-size: 1.3rem;
        font-weight: 700;
        padding: 1rem 3rem;
        border-radius: 50px;
        border: 2px solid rgba(74, 144, 217, 0.5);
        box-shadow: 0 8px 25px rgba(74, 144, 217, 0.4);
        transition: all 0.3s ease;
        width: 100%;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 35px rgba(74, 144, 217, 0.6);
        background: linear-gradient(135deg, #5ba3e8 0%, #3d6f9d 100%);
    }

    /* Result box styling */
    .result-box {
        padding: 2.5rem;
        border-radius: 20px;
        text-align: center;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 2rem 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.4);
        backdrop-filter: blur(10px);
        border: 3px solid;
    }

    .result-positive {
        background: linear-gradient(135deg, rgba(220, 53, 69, 0.95) 0%, rgba(176, 42, 55, 0.95) 100%);
        color: white;
        border-color: #a02834;
    }

    .result-negative {
        background: linear-gradient(135deg, rgba(40, 167, 69, 0.95) 0%, rgba(32, 134, 55, 0.95) 100%);
        color: white;
        border-color: #1e6b37;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(20, 40, 70, 0.95) 0%, rgba(30, 58, 95, 0.95) 100%);
        backdrop-filter: blur(10px);
    }

    [data-testid="stSidebar"] * {
        color: #e8f0f7 !important;
    }

    [data-testid="stSidebar"] h3 {
        color: #b8d4f1 !important;
        border-bottom: 2px solid rgba(74, 144, 217, 0.3);
        padding-bottom: 0.5rem;
    }

    /* Info box */
    .info-box {
        background: linear-gradient(135deg, rgba(70, 100, 140, 0.6) 0%, rgba(90, 120, 160, 0.55) 100%);
        border-left: 5px solid #4a90d9;
        padding: 1.2rem;
        border-radius: 10px;
        margin: 1rem 0;
        color: #1a1a2e;
        backdrop-filter: blur(5px);
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        font-weight: 500;
    }

    /* Success/Error/Info message styling */
    .stSuccess, .stError, .stInfo {
        background: rgba(30, 58, 95, 0.8) !important;
        color: white !important;
        border-radius: 10px !important;
        backdrop-filter: blur(5px);
    }

    /* Spinner color */
    .stSpinner > div {
        border-top-color: #4a90d9 !important;
    }

    /* Markdown text color */
    .info-card p, .info-card li {
        color: #2c3e50;
        font-weight: 500;
    }

    /* Footer styling */
    .footer {
        text-align: center;
        color: #b8d4f1;
        padding: 2rem;
        background: rgba(30, 58, 95, 0.6);
        border-radius: 15px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(74, 144, 217, 0.2);
    }

    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
    <div class="header-container">
        <h1 class="header-title">🏥 Heart Attack Prediction System</h1>

    </div>
""", unsafe_allow_html=True)

# Info banner
st.markdown("""
    <div class="info-banner">
        <span style="font-size: 1.5rem;">ℹ️</span>
        <div>
            <strong style="font-size: 1.05rem;">Important:</strong> 
            <span style="font-size: 0.95rem;">This is a predictive tool for educational purposes. Always consult with healthcare professionals for medical advice.</span>
        </div>
    </div>
""", unsafe_allow_html=True)


# Load the model
@st.cache_resource
def load_model():
    try:
        model_path = Path("assets") / "gbm_model.pkl"
        with open(model_path, 'rb') as file:
            model = pickle.load(file)
        return model
    except Exception as e:
        st.error(f"⚠️ Error loading model: {str(e)}")
        return None


model = load_model()

# Sidebar with information
with st.sidebar:
    st.markdown("### 📋 About This System")
    st.markdown("""
        This system uses advanced machine learning to predict heart attack risk based on clinical parameters.

        **Features:**
        - ✅ Real-time prediction
        - ✅ Accurate ML model
        - ✅ Easy-to-use interface
        - ✅ Instant results
    """)

    st.markdown("---")
    st.markdown("### ℹ️ How to Use")
    st.markdown("""
        1. Enter patient information
        2. Fill in clinical parameters
        3. Click 'Predict Risk'
        4. View results instantly
    """)

    st.markdown("---")
    st.markdown("### ⚕️ Medical Disclaimer")
    st.info("This tool is for screening purposes only. Always consult healthcare professionals for diagnosis.")

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown("#### 📋 Patient Information")

    age = st.number_input(
        "👤 Age (years)",
        min_value=1,
        max_value=120,
        value=50,
        help="Enter patient's age"
    )

    gender = st.selectbox(
        "⚧ Gender",
        options=[0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male",
        help="Select patient's gender"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown("#### 💉 Blood Work Parameters")

    blood_sugar = st.number_input(
        "🩸 Blood Sugar (mg/dL)",
        min_value=0.0,
        max_value=500.0,
        value=100.0,
        step=1.0,
        help="Fasting blood sugar level"
    )

    ck_mb = st.number_input(
        "🧪 CK-MB (ng/mL)",
        min_value=0.0,
        max_value=100.0,
        value=3.0,
        step=0.1,
        help="Creatine Kinase-MB enzyme level"
    )

    troponin = st.number_input(
        "🔬 Troponin (ng/mL)",
        min_value=0.0,
        max_value=50.0,
        value=0.01,
        step=0.01,
        format="%.3f",
        help="Cardiac troponin level"
    )
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown("#### 🫀 Vital Signs")

    heart_rate = st.number_input(
        "💓 Heart Rate (bpm)",
        min_value=30,
        max_value=250,
        value=75,
        help="Heart beats per minute"
    )

    systolic_bp = st.number_input(
        "📊 Systolic BP (mmHg)",
        min_value=70,
        max_value=250,
        value=120,
        help="Upper blood pressure reading"
    )

    diastolic_bp = st.number_input(
        "📉 Diastolic BP (mmHg)",
        min_value=40,
        max_value=150,
        value=80,
        help="Lower blood pressure reading"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # Info box about normal ranges
    st.markdown("""
        <div class="info-box">
            <strong>📊 Normal Ranges:</strong><br>
            • Blood Sugar: 70-100 mg/dL (fasting)<br>
            • Heart Rate: 60-100 bpm<br>
            • Blood Pressure: 120/80 mmHg<br>
            • CK-MB: < 5 ng/mL<br>
            • Troponin: < 0.04 ng/mL
        </div>
    """, unsafe_allow_html=True)

# Prediction button
st.markdown("<br>", unsafe_allow_html=True)
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    predict_button = st.button("🔍 Analyze Heart Attack Risk")

# Prediction logic
if predict_button:
    if model is not None:
        with st.spinner("🔄 Analyzing patient data..."):
            # Prepare input data
            input_data = np.array([[age, gender, heart_rate, systolic_bp,
                                    diastolic_bp, blood_sugar, ck_mb, troponin]])

            # Make prediction
            prediction = model.predict(input_data)[0]

            # Display results
            st.markdown("<br>", unsafe_allow_html=True)

            if prediction == 1:
                st.markdown("""
                    <div class="result-box result-positive">
                        ⚠️ HIGH RISK DETECTED<br>
                        <span style="font-size: 1.2rem; font-weight: 400;">
                        Heart attack indicators present
                        </span>
                    </div>
                """, unsafe_allow_html=True)

                st.error(
                    "🏥 **Recommendation:** Immediate medical consultation is strongly advised. This screening indicates potential cardiovascular concerns.")

                # Display risk factors
                st.markdown('<div class="info-card">', unsafe_allow_html=True)
                st.markdown("#### 🔍 Identified Risk Factors:")
                risk_factors = []

                if blood_sugar > 126:
                    risk_factors.append("🔸 Elevated blood sugar levels")
                if heart_rate > 100 or heart_rate < 60:
                    risk_factors.append("🔸 Abnormal heart rate")
                if systolic_bp > 130 or diastolic_bp > 80:
                    risk_factors.append("🔸 High blood pressure")
                if ck_mb > 5:
                    risk_factors.append("🔸 Elevated CK-MB enzyme")
                if troponin > 0.04:
                    risk_factors.append("🔸 Elevated troponin levels")
                if age > 55:
                    risk_factors.append("🔸 Age factor")

                if risk_factors:
                    for factor in risk_factors:
                        st.markdown(f"<p style='color: #000000; margin: 0.3rem 0;'>• {factor}</p>",
                                    unsafe_allow_html=True)
                else:
                    st.markdown(
                        "<p style='color: #000000;'>Multiple risk indicators detected. Please consult a healthcare professional.</p>",
                        unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            else:
                st.markdown("""
                    <div class="result-box result-negative">
                        ✅ LOW RISK DETECTED<br>
                        <span style="font-size: 1.2rem; font-weight: 400;">
                        No significant heart attack indicators
                        </span>
                    </div>
                """, unsafe_allow_html=True)

                st.success(
                    "💚 **Good News:** The screening suggests low cardiovascular risk. Continue maintaining a healthy lifestyle!")

                st.markdown('<div class="info-card">', unsafe_allow_html=True)
                st.markdown("#### 💡 Healthy Heart Tips:")
                st.markdown("""
                <p style='background-color: #000000; color: #FFFFFF;'>

                • 🥗 Maintain a balanced diet<br>
                • 🏃 Regular physical activity<br>
                • 🚭 Avoid smoking<br>
                • 🧘 Manage stress levels<br>
                • 💊 Regular health check-ups
                </p>
                """, unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.error("❌ Model not loaded. Please check if the model file exists in the 'assets' folder.")

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")
st.markdown("""
    <div class="footer">
        <p style="font-size: 1rem; margin: 0;">
            <strong>Heart Attack Prediction System</strong> | Powered by Machine Learning<br>
        </p>
        <p style="font-size: 0.9rem; margin-top: 0.5rem; color: #b8d4f1;">
            ⚕️ Always consult with healthcare professionals for medical advice
        </p>
        <p style="font-size: 0.9rem; margin-top: 0.5rem; color: #b8d4f1;">
            Developed By: Shaban Hussain
        </p>
    </div>
""", unsafe_allow_html=True)