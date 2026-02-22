import pickle
import numpy as np

# Load model and vectorizer
model = pickle.load(open("D:\sentiment-analysis-assesments\model_saved\model.pkl", "rb"))
vector = pickle.load(open("D:\sentiment-analysis-assesments\model_saved\vector.pkl", "rb"))

def predict_sentiment(text):
    text = str(text)
    text_vector = vector.transform([text])
    prediction = model.predict(text_vector)[0]
    confidence = np.max(model.predict_proba(text_vector))
    return prediction, round(confidence * 100, 2)

if __name__ == "__main__":
    user_input = input("Enter your review: ")
    sentiment, confidence = predict_sentiment(user_input)

    print("\nPredicted Sentiment:", sentiment)
    print("Confidence Score:", confidence, "%")