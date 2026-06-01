import pickle

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

query = input("Ask a question: ")

query_vector = vectorizer.transform([query])

prediction = model.predict(query_vector)

print("Intent:", prediction[0])