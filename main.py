
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Simple custom dataset (you can expand this)
data = {
    "text": [
        "Government launches new health scheme",
        "Scientists discover cure for rare disease",
        "Celebrity says earth is flat",
        "Fake news spreads about alien invasion",
        "New technology improves education system",
        "False claim about miracle weight loss pill"
    ],
    "label": ["real", "real", "fake", "fake", "real", "fake"]
}

df = pd.DataFrame(data)

# Split data
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.3, random_state=42)

# TF-IDF vectorization
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Evaluate
predictions = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, predictions))

# Test input
print("\nEnter your own news text (type 'exit' to stop)")
while True:
    user_input = input("News: ")
    if user_input.lower() == "exit":
        print("Exiting...")
        break
    user_vec = vectorizer.transform([user_input])
    result = model.predict(user_vec)
    print("Prediction:", result[0])
