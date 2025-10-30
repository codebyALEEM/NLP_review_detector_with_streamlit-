import streamlit as st
import pickle 
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

import streamlit as st
st.markdown(
    """
    <style>
    .stApp {
        background-image: linear-gradient(rgba(0, 0, 0, 0.6), rgba(0, 0, 0, 0.6)),
                          url("https://upload.wikimedia.org/wikipedia/commons/b/b4/RESTAURANT.jpg");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Load model and vectorizer

model = pickle.load(open('sentiment_model.pkl','rb'))
vectorizer = pickle.load(open('tfidf_vectorizer.pkl','rb'))

#Text preprocessing

def preprocess_text(text):
    nltk.download('stopwords')
    ps = PorterStemmer()
    review = re.sub('[^a-zA-Z]',' ',text)
    review = review.lower().split()
    review = [ps.stem(word) for word in review if word not in set(stopwords.words('english'))]
    return ' '.join(review)

# Streamlit UI

st.set_page_config(page_title="Restaurant Review Classifier", page_icon="🍽️", layout="centered")

st.title("🍽️ Restaurant Review Sentiment Classifier")
st.markdown("Enter a review below to predict whether the customer **liked** the restaurant or not.")

user_input = st.text_area("📝 Your Review", placeholder="Type your review here...")

if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter a review before predicting")
    else:
        cleaned = preprocess_text(user_input)
        vectorized = vectorizer.transform([cleaned]).toarray()
        prediction = model.predict(vectorized)[0]
        
        if prediction == 1:
            st.success("✅ Positive Sentiment: The customer **liked** the restaurant!")
        else:
            st.error("❌ Negative Sentiment: The customer **did not like** the restaurant.")
     
    