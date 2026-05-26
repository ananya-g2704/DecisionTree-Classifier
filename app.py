import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# ---------------- LOAD DATASET ----------------

df = pd.read_csv("data/heart.csv")

# ---------------- LOAD MODEL ----------------

model = pickle.load(open('models/decision_tree_model.pkl', 'rb'))
scaler = pickle.load(open('models/scaler.pkl', 'rb'))

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(to right, #fbc2eb, #a6c1ee);
    color: #2d2d2d;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.title {
    font-size: 55px;
    font-weight: bold;
    text-align: center;
    color: #5b4b8a;
    margin-bottom: 10px;
}

.subtitle {
    text-align: center;
    font-size: 22px;
    color: #374151;
    margin-bottom: 40px;
}

.glass {
    background: rgba(255,255,255,0.35);
    padding: 30px;
    border-radius: 25px;
    backdrop-filter: blur(12px);
    box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    margin-bottom: 30px;
}

.result-box {
    background-color: rgba(255,255,255,0.6);
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
    margin-top: 25px;
}

.stButton>button {
    width: 100%;
    background: linear-gradient(to right, #ff9a9e, #fad0c4);
    color: #374151;
    font-size: 22px;
    font-weight: bold;
    border-radius: 15px;
    height: 60px;
    border: none;
}

.stButton>button:hover {
    background: linear-gradient(to right, #fad0c4, #ff9a9e);
}

</style>
""", unsafe_allow_html=True)


# ---------------- TITLE ----------------

st.markdown(
    '<div class="title">❤️ Heart Disease Prediction</div>',
    unsafe_allow_html=True
)


# ---------------- DATASET OVERVIEW ----------------

st.markdown("## 📊 Dataset Overview")

card1, card2, card3, card4 = st.columns(4)

with card1:
    st.markdown(f"""
    <div style="
        background: rgba(255,255,255,0.4);
        padding: 20px;
        border-radius: 20px;
        text-align: center;
    ">
        <h3>📄 Rows</h3>
        <h1>{df.shape[0]}</h1>
    </div>
    """, unsafe_allow_html=True)

with card2:
    st.markdown(f"""
    <div style="
        background: rgba(255,255,255,0.4);
        padding: 20px;
        border-radius: 20px;
        text-align: center;
    ">
        <h3>📊 Columns</h3>
        <h1>{df.shape[1]}</h1>
    </div>
    """, unsafe_allow_html=True)

with card3:
    st.markdown(f"""
    <div style="
        background: rgba(255,255,255,0.4);
        padding: 20px;
        border-radius: 20px;
        text-align: center;
    ">
        <h3>❌ Missing</h3>
        <h1>{df.isnull().sum().sum()}</h1>
    </div>
    """, unsafe_allow_html=True)

with card4:
    st.markdown(f"""
    <div style="
        background: rgba(255,255,255,0.4);
        padding: 20px;
        border-radius: 20px;
        text-align: center;
    ">
        <h3>🎯 Classes</h3>
        <h1>{df['target'].nunique()}</h1>
    </div>
    """, unsafe_allow_html=True)

# ---------------- DATASET PREVIEW ----------------

st.markdown("## 🔍 Dataset Preview")

st.dataframe(df.head(), use_container_width=True)


# ---------------- PATIENT DETAILS SECTION ----------------

st.markdown("""
<h2 style='text-align:center; color:#5b4b8a;'>
❤️ Enter Patient Details
</h2>
""", unsafe_allow_html=True)

left, center, right = st.columns([1,3,1])

with center:


    # ---------- ROW 1 ----------

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age",
            min_value=1
        )

    with col2:
        sex = st.selectbox(
            "Sex",
            ["Female", "Male"]
        )

    with col3:
        cp = st.selectbox(
            "Chest Pain Type",
            [0,1,2,3]
        )

    # ---------- ROW 2 ----------

    col4, col5, col6 = st.columns(3)

    with col4:
        trestbps = st.number_input(
            "Resting Blood Pressure"
        )

    with col5:
        chol = st.number_input(
            "Cholesterol"
        )

    with col6:
        fbs = st.selectbox(
            "Fasting Blood Sugar",
            [0,1]
        )

    # ---------- ROW 3 ----------

    col7, col8, col9 = st.columns(3)

    with col7:
        restecg = st.selectbox(
            "Rest ECG",
            [0,1,2]
        )

    with col8:
        thalach = st.number_input(
            "Max Heart Rate"
        )

    with col9:
        exang = st.selectbox(
            "Exercise Induced Angina",
            [0,1]
        )

    # ---------- ROW 4 ----------

    col10, col11, col12 = st.columns(3)

    with col10:
        oldpeak = st.number_input(
            "Oldpeak"
        )

    with col11:
        slope = st.selectbox(
            "Slope",
            [0,1,2]
        )

    with col12:
        ca = st.selectbox(
            "Major Vessels",
            [0,1,2,3,4]
        )

    # ---------- ROW 5 ----------

    col13, col14, col15 = st.columns(3)

    with col14:
        thal = st.selectbox(
            "Thal",
            [0,1,2,3]
        )

    # ---------- ENCODING ----------

    sex_value = 1 if sex == "Male" else 0

    # ---------- BUTTON ----------

    predict_button = st.button(
        "Predict Heart Disease",
        use_container_width=True
    )

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- PREDICTION ----------------

if predict_button:

    input_data = np.array([[

        age,
        sex_value,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal

    ]])

    # Scaling
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    # ---------------- RESULT ----------------

    if prediction[0] == 1:

        result = "⚠️ High Chance of Heart Disease"
        color = "red"

    else:

        result = "✅ Heart Looks Healthy"
        color = "green"

    st.markdown(f"""
    <div class="result-box" style="color:{color};">
        {result}
    </div>
    """, unsafe_allow_html=True)

    # ---------------- PLOT ----------------

    st.markdown("""
    <h2 style='text-align:center; color:#5b4b8a;'>
    📈 Prediction Visualization
    </h2>
    """, unsafe_allow_html=True)

    labels = ['Healthy', 'Disease']

    values = [0, 0]

    if prediction[0] == 1:
        values[1] = 1
    else:
        values[0] = 1

    fig, ax = plt.subplots(figsize=(6,4))

    bars = ax.bar(labels, values)

    ax.set_ylabel("Prediction")

    ax.set_title("Heart Disease Prediction")

    # Add values on bars

    for bar in bars:

        yval = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width()/2,
            yval,
            f'{int(yval)}',
            ha='center',
            va='bottom'
        )

    st.pyplot(fig)

