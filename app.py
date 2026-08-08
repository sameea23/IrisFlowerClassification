import streamlit as st
import pandas as pd
import joblib


# PAGE CONFIG
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide"
)

# LOAD MODEL
@st.cache_resource
def load_model():
    return joblib.load("iris_kn_model.pkl")


model = load_model()

# CSS
st.markdown(
    """
    <style>

    /* Page */

    .stApp {
        background-color: #f7f9fc;
    }

    .block-container {
        max-width: 1100px;
        padding-top: 3rem;
        padding-bottom: 3rem;
    }


    /* Hero */

    .hero {
        padding: 35px;
        border-radius: 20px;
        background: linear-gradient(135deg, #e8f5f0, #eef3ff);
        border: 1px solid #dce6e4;
        margin-bottom: 30px;
    }

    .hero-small {
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #52796f;
        margin-bottom: 8px;
    }

    .hero-title {
        font-size: 42px;
        font-weight: 800;
        color: #17252a;
        margin-bottom: 10px;
    }

    .hero-text {
        font-size: 16px;
        color: #657277;
        line-height: 1.6;
        max-width: 700px;
    }


    /* Section headings */

    .section-title {
        font-size: 22px;
        font-weight: 750;
        color: #17252a;
        margin-top: 20px;
        margin-bottom: 5px;
    }

    .section-text {
        color: #718087;
        font-size: 14px;
        margin-bottom: 20px;
    }


    /* Input boxes */

    div[data-testid="stNumberInput"] {
        background: white;
        padding: 15px;
        border-radius: 14px;
        border: 1px solid #e0e6e8;
    }


    /* Button */

    div.stButton > button {
        width: 100%;
        border-radius: 12px;
        height: 50px;
        font-size: 16px;
        font-weight: 700;
        border: none;
        background-color: #52796f;
        color: white;
    }

    div.stButton > button:hover {
        background-color: #3f6259;
        color: white;
    }


    /* Prediction */

    .prediction {
        background: white;
        border-radius: 20px;
        padding: 30px;
        margin-top: 25px;
        margin-bottom: 30px;
        text-align: center;
        border: 1px solid #dfe7e5;
        box-shadow: 0 6px 20px rgba(0,0,0,0.05);
    }

    .prediction-label {
        color: #7a878c;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .prediction-value {
        color: #294c43;
        font-size: 32px;
        font-weight: 800;
        margin-top: 8px;
    }


    /* Information cards */

    .info {
        background: white;
        border: 1px solid #e1e7e9;
        border-radius: 16px;
        padding: 20px;
        min-height: 110px;
    }

    .info-title {
        color: #17252a;
        font-weight: 700;
        font-size: 15px;
        margin-bottom: 8px;
    }

    .info-value {
        color: #68767b;
        font-size: 14px;
    }


    /* Footer */

    .footer {
        text-align: center;
        color: #899398;
        font-size: 13px;
        margin-top: 50px;
        padding-top: 20px;
        border-top: 1px solid #e1e6e8;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# HERO
st.markdown(
    """
    <div class="hero">
        <div class="hero-small">
            Machine Learning · Classification
        </div>
        <div class="hero-title">
            Iris Flower Classifier
        </div>
        <div class="hero-text">
            Enter four measurements of an Iris flower and use
            a trained K-Nearest Neighbors model to identify
            its species.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# INPUTS
st.markdown(
    """
    <div class="section-title">
        Flower Measurements
    </div>
    <div class="section-text">
        Enter the measurements in centimeters.
    </div>
    """,
    unsafe_allow_html=True
)


col1, col2 = st.columns(2)


with col1:

    sepal_length = st.number_input(
        "Sepal Length",
        min_value=0.0,
        max_value=10.0,
        value=5.1,
        step=0.1
    )

    sepal_width = st.number_input(
        "Sepal Width",
        min_value=0.0,
        max_value=10.0,
        value=3.5,
        step=0.1
    )


with col2:

    petal_length = st.number_input(
        "Petal Length",
        min_value=0.0,
        max_value=10.0,
        value=1.4,
        step=0.1
    )

    petal_width = st.number_input(
        "Petal Width",
        min_value=0.0,
        max_value=10.0,
        value=0.2,
        step=0.1
    )


st.write("")

predict = st.button("Predict Species")

# PREDICTION
if predict:

    input_data = pd.DataFrame(
        [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]],
        columns=[
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width"
        ]
    )

    prediction = model.predict(input_data)[0]


    # Prediction card
    st.markdown(
        f"""
        <div class="prediction">
            <div class="prediction-label">
                Predicted Species
            </div>
            <div class="prediction-value">
                {prediction}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


    # PROBABILITIES
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)[0]

        st.markdown(
            """
            <div class="section-title">
                Prediction Probabilities
            </div>
            <div class="section-text">
                Probability distribution across the three Iris species.
            </div>
            """,
            unsafe_allow_html=True
        )

        for species, probability in zip(
            model.classes_,
            probabilities
        ):

            col1, col2 = st.columns([5, 1])

            with col1:

                st.markdown(
                    f"""
                    <div style="
                        font-size:14px;
                        font-weight:600;
                        color:#33444a;
                        margin-bottom:4px;
                    ">
                        {species}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.progress(float(probability))

            with col2:

                st.markdown(
                    f"""
                    <div style="
                        text-align:right;
                        font-weight:700;
                        padding-top:20px;
                        color:#33444a;
                    ">
                        {probability * 100:.1f}%
                    </div>
                    """,
                    unsafe_allow_html=True
                )

# MODEL INFORMATION
st.markdown(
    """
    <div class="section-title">
        Model Information
    </div>
    """,
    unsafe_allow_html=True
)


col1, col2, col3 = st.columns(3)


with col1:

    st.markdown(
        """
        <div class="info">
            <div class="info-title">
                Algorithm
            </div>
            <div class="info-value">
                K-Nearest Neighbors
            </div>
        </div>
        """,unsafe_allow_html=True
    )


with col2:

    st.markdown(
        """
        <div class="info">
            <div class="info-title">
                Input Features
            </div>
            <div class="info-value">
                4 flower measurements
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


with col3:
    st.markdown(
    """
    <div class="info">
        <div class="info-title">
            Classes
        </div>
        <div class="info-value">
            Setosa · Versicolor · Virginica
        </div>
    </div>
    """,unsafe_allow_html=True
    )

# FOOTER
st.markdown(
    """
    <div class="footer">
        Iris Flower Classification · Machine Learning Application
    </div>
    """,
    unsafe_allow_html=True
    )