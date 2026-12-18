from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path(__file__).parent / "data" / "train.txt"

st.set_page_config(
    page_title="Text Emotion Detector",
    page_icon="💬",
    layout="centered",
)

@st.cache_resource
def train_model():
    # Each line in train.txt follows: sentence;emotion
    data = pd.read_csv(
        DATA_PATH,
        sep=";",
        header=None,
        names=["text", "emotion"],
        engine="python",
        on_bad_lines="skip",
    )
    data = data.dropna()
    data["text"] = data["text"].astype(str).str.strip()
    data["emotion"] = data["emotion"].astype(str).str.strip().str.lower()
    data = data[(data["text"] != "") & (data["emotion"] != "")]

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"],
        data["emotion"],
        test_size=0.20,
        random_state=42,
        stratify=data["emotion"],
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=30000,
            sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        )),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )

    # Refit on all available examples for the final prediction model.
    model.fit(data["text"], data["emotion"])
    return model, accuracy, report, data, len(X_train), len(X_test)


st.title("💬 Text Emotion Detector")
st.write(
    "Enter a sentence and the model will predict the emotion expressed in it. "
    "This project uses TF-IDF features and Logistic Regression."
)

if not DATA_PATH.exists():
    st.error("Dataset not found. Please place train.txt inside the data folder.")
    st.stop()

with st.spinner("Training the model for the first time..."):
    model, accuracy, report, data, train_size, test_size = train_model()

st.success("Model is ready!")

col1, col2, col3 = st.columns(3)
col1.metric("Dataset rows", f"{len(data):,}")
col2.metric("Training rows", f"{train_size:,}")
col3.metric("Test accuracy", f"{accuracy:.1%}")

st.divider()
st.subheader("Try a sentence")

user_text = st.text_area(
    "Type something:",
    placeholder="Example: I am really happy with my progress today!",
    height=120,
)

if st.button("Analyze emotion", type="primary", use_container_width=True):
    if not user_text.strip():
        st.warning("Please enter a sentence first.")
    else:
        predicted_emotion = model.predict([user_text])[0]
        probabilities = model.predict_proba([user_text])[0]
        classes = model.named_steps["classifier"].classes_
        probability_table = (
            pd.DataFrame({"Emotion": classes, "Probability": probabilities})
            .sort_values("Probability", ascending=False)
        )

        emoji = {
            "joy": "😊",
            "sadness": "😢",
            "anger": "😡",
            "fear": "😨",
            "love": "❤️",
            "surprise": "😮",
        }.get(predicted_emotion, "💬")

        st.subheader("Prediction")
        st.markdown(f"## {emoji} {predicted_emotion.title()}")
        st.caption(
            f"Model confidence: {probability_table.iloc[0]['Probability']:.1%}"
        )

        st.subheader("Probability for each emotion")
        chart_data = probability_table.set_index("Emotion")
        st.bar_chart(chart_data)

st.divider()
with st.expander("View model evaluation"):
    st.write("Accuracy is measured on a held-out 20% test split.")
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.round(3), use_container_width=True)

with st.expander("Explore the dataset"):
    st.write("Emotion label distribution:")
    counts = data["emotion"].value_counts().rename_axis("Emotion").to_frame("Rows")
    st.dataframe(counts, use_container_width=True)
    st.write("Sample records:")
    st.dataframe(data.sample(min(10, len(data)), random_state=42),
                 use_container_width=True)

st.caption(
    "Note: This is an educational emotion classifier. It predicts patterns "
    "learned from the dataset and cannot reliably determine a person's true feelings."
)
