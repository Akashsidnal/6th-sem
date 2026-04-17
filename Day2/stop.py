text = "This is a simple NLP example"

custom_stopwords = ["is", "a"]

words = text.split()

filtered = [w for w in words if w not in custom_stopwords]

print(filtered)