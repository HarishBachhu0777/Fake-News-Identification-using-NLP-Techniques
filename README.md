# Fake-News-Identification-using-NLP-Techniques
This is a simple Fake News Detection system built using Natural Language Processing (NLP) and Machine Learning. The model can classify a news statement as real or fake based on patterns learned from the training data.

## How it Works
- Text data is converted into numerical form using TF-IDF
- A Naive Bayes model is trained on the dataset
- The model predicts whether the news is real or fake

---

## Technologies Used
- Python
- Scikit-learn
- Pandas
- TF-IDF Vectorizer

---

## How to Run

1. Install dependencies:
   pip install -r requirements.txt

2. Run the project:
   python main.py

3. Enter your own news text to test

---

## Example

Input: "Scientists discovered new planet"  
Output: real  

Input: "Aliens landed in my backyard"  
Output: fake  

---

## What I Learned
- Text preprocessing using NLP
- TF-IDF vectorization
- Machine learning classification

---

## Future Improvements
- Use a larger dataset
- Improve model accuracy
- Add web interface




