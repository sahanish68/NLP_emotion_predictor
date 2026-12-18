# Text Emotion Detector (Streamlit)

A beginner-friendly NLP project that classifies a sentence into one of six emotion labels using **TF-IDF + Logistic Regression**.

## Dataset

The supplied `data/train.txt` contains 16,000 lines. Each line uses this format:

```text
sentence text;emotion_label
```

The labels in this file are: `joy`, `sadness`, `anger`, `fear`, `love`, and `surprise`.

This is therefore a **multi-class emotion classification** project, not binary positive/negative sentiment classification.

## Project structure

```text
emotion_analysis_streamlit/
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── train.txt
```

## Run locally

1. Extract the ZIP file.
2. Open a terminal in the project folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Start Streamlit:

```bash
streamlit run app.py
```

Streamlit will open the app in your browser.

## How it works

1. Read the text and emotion label from each line.
2. Split the dataset into training (80%) and testing (20%) sets.
3. Convert text into numerical features using `TfidfVectorizer`.
4. Train `LogisticRegression` on those features.
5. Evaluate accuracy on the held-out test set.
6. Refit the model on the complete dataset and predict the emotion for new text.
7. Display the predicted emotion and class probabilities in Streamlit.

## Important note

The displayed probability is the model's estimated class probability, not a guaranteed measure of a person's actual emotion. Dataset quality and class imbalance affect performance.
