# # train_text_classifier.py
# import pandas as pd
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import classification_report, accuracy_score
# import joblib

# # 1. Load data
# df = pd.read_csv("text_dataset.csv")

# # 2. (Optional) simple preprocessing
# df['description'] = df['description'].str.lower().str.replace(r'[^a-z0-9\s]', ' ', regex=True)

# # 3. Split
# X_train, X_test, y_train, y_test = train_test_split(
#     df['description'], df['department'], test_size=0.2, random_state=42, stratify=df['department']
# )

# # 4. Vectorize (TF-IDF)
# vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1,2))
# X_train_vec = vectorizer.fit_transform(X_train)
# X_test_vec = vectorizer.transform(X_test)

# # 5. Train classifier
# clf = LogisticRegression(max_iter=1000)
# clf.fit(X_train_vec, y_train)

# # 6. Evaluate
# y_pred = clf.predict(X_test_vec)
# print("Accuracy:", accuracy_score(y_test, y_pred))
# print("\nClassification Report:\n", classification_report(y_test, y_pred))

# # 7. Save model and vectorizer
# joblib.dump(clf, "text_classifier.pkl")
# joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

# print("Model + vectorizer saved: text_classifier.pkl, tfidf_vectorizer.pkl")



import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

# 1. Load dataset
df = pd.read_csv(r"C:\Users\tejas\OneDrive\ドキュメント\2nd year\edi_2nd year\text_detector_final\text_dataset.csv")

# 2. Split features and labels
X = df['description']
y = df['department']

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Convert text to numbers
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Train classifier
clf = MultinomialNB()
clf.fit(X_train_vec, y_train)

# 6. Make predictions
y_pred = clf.predict(X_test_vec)

# 7. Print results
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 8. Function to predict new text
def predict_department(text):
    text_vec = vectorizer.transform([text])
    pred = clf.predict(text_vec)[0]
    return pred

# Example:
new_issue = "Pothole near MG Road"
print("\nNew Issue Prediction:", predict_department(new_issue))

import joblib

# Save trained model
joblib.dump(clf, "text_classifier.pkl")

# Save vectorizer
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")
