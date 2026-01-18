import pickle

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

text = ["This essay is written by me without any AI help"]
text_vec = vectorizer.transform(text)

result = model.predict(text_vec)

if result[0] == 1:
    print("AI Generated Text 🤖")
else:
    print("Human Written Text 👤")
