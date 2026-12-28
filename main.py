import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Balanced sample dataset
data = {
    "text": [
        "Government launches new public health scheme",
        "Scientists discover new planet in distant solar system",
        "Researchers publish peer-reviewed climate study",
        "New renewable energy policy approved by parliament",
        "University engineers develop low-cost water filter",
        "Central bank announces quarterly interest rate decision",
        "New technology improves rural education infrastructure",
        "Space agency successfully launches weather satellite",
        "Aliens landed in my backyard last night",
        "Celebrity claims earth is completely flat",
        "Fake news spreads about sudden alien invasion",
        "Miracle weight loss pill melts fat overnight without diet",
        "Secret underground city discovered beneath local park",
        "Drinking saltwater cures all viral infections instantly",
        "Time traveler from year 3000 warns about tomorrow",
        "Wi-Fi signals turn tap water into magnetic liquid"
    ],
    "label": [
        "real", "real", "real", "real", "real", "real", "real", "real",
        "fake", "fake", "fake", "fake", "fake", "fake", "fake", "fake"
    ]
}

df = pd.DataFrame(data)

# Stratified train-test split so both classes are evenly represented
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
)

# TF-IDF vectorization
vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Multinomial Naive Bayes model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Evaluate on test split
predictions = model.predict(X_test_vec)
print(f"Test Accuracy: {accuracy_score(y_test, predictions):.2f}")

# Interactive CLI prediction loop
print("\nFake News Classifier (type 'exit' to stop)")
while True:
    user_input = input("News: ").strip()
    if not user_input:
        continue
    if user_input.lower() == "exit":
        print("Exiting...")
        break

    user_vec = vectorizer.transform([user_input])
    result = model.predict(user_vec)[0]
    print(f"Prediction: {result}")
