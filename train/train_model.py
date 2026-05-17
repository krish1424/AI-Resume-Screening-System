import pandas as pd
import re
import joblib
import matplotlib.pyplot as plt
import spacy

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report
)


# ==========================================
# LOAD SPACY MODEL
# ==========================================

print("\nLoading spaCy Model...\n")

nlp = spacy.load(
    "en_core_web_sm",
    disable=["parser", "ner"]
)

print("spaCy Loaded Successfully")


# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading Dataset...\n")

df = pd.read_csv("dataset/resume_dataset.csv")

resume_column = "Resume_str"
category_column = "Category"

print("Dataset Loaded Successfully")

print(f"\nDataset Shape: {df.shape}")


# ==========================================
# REMOVE NULL VALUES
# ==========================================

df = df.dropna()

print(f"\nAfter Removing Null Values: {df.shape}")


# ==========================================
# REMOVE DUPLICATES
# ==========================================

df = df.drop_duplicates()

print(f"After Removing Duplicates: {df.shape}")


# ==========================================
# REMOVE VERY SMALL CLASSES
# ==========================================

min_samples = 30

category_counts = df[category_column].value_counts()

valid_categories = category_counts[
    category_counts >= min_samples
].index

df = df[
    df[category_column].isin(valid_categories)
]

print(f"\nAfter Removing Rare Categories: {df.shape}")


# ==========================================
# TEXT PREPROCESSING
# ==========================================

print("\nCleaning Resume Text...\n")


def basic_clean(text):

    text = str(text)

    # Remove URLs
    text = re.sub(r'http\\S+', ' ', text)

    # Remove hashtags
    text = re.sub(r'#\\S+', ' ', text)

    # Remove mentions
    text = re.sub(r'@\\S+', ' ', text)

    # Remove special characters
    text = re.sub(r'[^A-Za-z ]', ' ', text)

    # Lowercase
    text = text.lower()

    # Remove extra spaces
    text = re.sub(r'\\s+', ' ', text).strip()

    return text


# Apply basic preprocessing first
texts = df[resume_column].apply(basic_clean)


# ==========================================
# FAST SPACY BATCH PROCESSING
# ==========================================

cleaned_resumes = []

docs = nlp.pipe(
    texts,
    batch_size=64
)

for doc in docs:

    tokens = [

        token.lemma_

        for token in doc

        if (
            not token.is_stop and
            not token.is_punct and
            len(token.text) > 2
        )

    ]

    cleaned_resumes.append(
        " ".join(tokens)
    )

df[resume_column] = cleaned_resumes

print("Resume Cleaning Completed")


# ==========================================
# OPTIONAL GRAPH
# ==========================================

plt.figure(figsize=(14, 6))

df[category_column].value_counts().plot(
    kind='bar'
)

plt.title("Resume Category Distribution")

plt.xlabel("Category")

plt.ylabel("Count")

plt.xticks(rotation=90)

plt.tight_layout()

plt.show()


# ==========================================
# FEATURES & LABELS
# ==========================================

X = df[resume_column]

y = df[category_column]


# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain-Test Split Completed")


# ==========================================
# ADVANCED NLP PIPELINE
# ==========================================

model = Pipeline([

    (

        'tfidf',

        TfidfVectorizer(

            stop_words='english',

            max_df=0.90,

            min_df=2,

            sublinear_tf=True,

            ngram_range=(1, 3),

            max_features=15000

        )

    ),

    (

        'classifier',

        LinearSVC(

            class_weight='balanced',

            C=1.5,

            max_iter=20000

        )

    )

])


# ==========================================
# TRAIN MODEL
# ==========================================

print("\nTraining Advanced NLP Model...\n")

model.fit(X_train, y_train)

print("Model Training Completed")


# ==========================================
# PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# ACCURACY
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print(f"\nFinal Accuracy: {accuracy * 100:.2f}%\n")


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("Classification Report:\n")

print(

    classification_report(

        y_test,
        y_pred,

        zero_division=0

    )

)


# ==========================================
# SAVE MODEL
# ==========================================

joblib.dump(
    model,
    'models/resume_classifier.pkl'
)

print("\nModel Saved Successfully")


# ==========================================
# COMPLETED
# ==========================================

print("\nTraining Pipeline Completed Successfully")