Fake News Identification using NLP

A binary text classification system built with Python, Scikit-learn, and TF-IDF vectorization to classify news statements as real or fake.

How It Works

1. Text Vectorization: Converts raw news headlines/statements into numerical TF-IDF features using TfidfVectorizer.
2. Classification: Trains a Multinomial Naive Bayes (MultinomialNB) classifier on labeled news samples.
3. Prediction: Evaluates custom user-entered statements via the command line and outputs whether the statement is classified as real or fake.

Tech Stack

• Language: Python 3.x
• Libraries: Scikit-learn, Pandas

Project Structure

Show Code
Download diagram SVG
(Note: If you have a CSV dataset file in this folder, add it to the list above.)

Setup & Usage

1. Install the required libraries:bash
pip install -r requirements.txt
Use code with caution.
2. Run the script:bash
python main.py
Use code with caution.
3. Enter a news headline or statement when prompted to see the prediction.

Sample Output

text
Input: "Scientists discovered new planet"
Output: real

Input: "Aliens landed in my backyard"
Output: fake
Use code with caution.

Planned Enhancements

• Train on a larger benchmark dataset (such as WELFake or LIAR) and report precision/recall metrics.
• Add text preprocessing (stopword removal and lemmatization) and a simple Streamlit/FastAPI web interface.

Author

Harish Bachhu
