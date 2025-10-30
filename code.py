# Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
import nltk
import pickle

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# Load Dataset
dataset = pd.read_csv(r'C:\Users\VICTUS\Downloads\Restaurant_Reviews.tsv', delimiter='\t', quoting=3)

# Duplicate Data (for demo purposes)
data_dup = pd.concat([dataset, dataset], ignore_index=True)
data_dup.to_csv('new_dataset.csv', index=False)
dataset_new = pd.read_csv('new_dataset.csv')

# Text Cleaning & Preprocessing
nltk.download('stopwords')
corpus = []
ps = PorterStemmer()

for i in range(len(dataset_new)):
    review = re.sub('[^a-zA-Z]', ' ', dataset_new['Review'][i])
    review = review.lower().split()
    review = [ps.stem(word) for word in review if word not in set(stopwords.words('english'))]
    corpus.append(' '.join(review))

# Feature Extraction
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(corpus).toarray()
y = dataset_new['Liked']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=0)

# Model Training
model = RandomForestClassifier(random_state=0)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
acc = accuracy_score(y_test, y_pred)
bias = model.score(X_train, y_train)
variance = model.score(X_test, y_test)

print("Confusion Matrix:\n", cm)
print("Accuracy Score:", acc)
print("Bias (Train Accuracy):", bias)
print("Variance (Test Accuracy):", variance)

# Save Model & Vectorizer
with open('sentiment_model.pkl', 'wb') as model_file:
    pickle.dump(model, model_file)

with open('tfidf_vectorizer.pkl', 'wb') as vec_file:
    pickle.dump(vectorizer, vec_file)