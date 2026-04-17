import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Download NLTK resources (run once)
nltk.download('stopwords')
nltk.download('wordnet')

# -------------------------------
# Step 1: Text Cleaning
# -------------------------------
def clean_text(text):
    text = re.sub(r'<.*?>', '', text)              # Remove HTML tags
    text = re.sub(r'[^a-zA-Z]', ' ', text)         # Remove special chars & digits
    text = text.lower()                            # Lowercase
    text = re.sub(r'\s+', ' ', text).strip()       # Remove extra spaces
    return text

# -------------------------------
# Step 2: Stop Word Removal
# -------------------------------
stop_words = set(stopwords.words('english'))

def remove_stopwords(text):
    return ' '.join([word for word in text.split() if word not in stop_words])

# -------------------------------
# Step 3: Stemming vs Lemmatization
# -------------------------------
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def apply_stemming(text):
    return ' '.join([stemmer.stem(word) for word in text.split()])

def apply_lemmatization(text):
    return ' '.join([lemmatizer.lemmatize(word) for word in text.split()])

# -------------------------------
# Example Corpus (replace with email dataset)
# -------------------------------
corpus = [
    "<html>Congratulations! You've won a prize!!!</html>",
    "Meeting scheduled tomorrow at 10am, please confirm attendance.",
    "Cheap meds available now, click here!!!",
    "Your invoice for last month is attached."
]

labels = [1, 0, 1, 0]  # 1 = spam, 0 = not spam

# -------------------------------
# Apply Pipeline
# -------------------------------
processed_corpus_stem = []
processed_corpus_lemma = []

for text in corpus:
    cleaned = clean_text(text)
    no_stop = remove_stopwords(cleaned)
    processed_corpus_stem.append(apply_stemming(no_stop))
    processed_corpus_lemma.append(apply_lemmatization(no_stop))

# -------------------------------
# Step 4: Feature Extraction (BoW)
# -------------------------------
vectorizer_stem = CountVectorizer()
X_stem = vectorizer_stem.fit_transform(processed_corpus_stem)

vectorizer_lemma = CountVectorizer()
X_lemma = vectorizer_lemma.fit_transform(processed_corpus_lemma)

# -------------------------------
# Step 5: Classification
# -------------------------------
X_train_s, X_test_s, y_train, y_test = train_test_split(X_stem, labels, test_size=0.5, random_state=42)
X_train_l, X_test_l, _, _ = train_test_split(X_lemma, labels, test_size=0.5, random_state=42)

model_stem = MultinomialNB()
model_stem.fit(X_train_s, y_train)
y_pred_s = model_stem.predict(X_test_s)

model_lemma = MultinomialNB()
model_lemma.fit(X_train_l, y_train)
y_pred_l = model_lemma.predict(X_test_l)

print("Accuracy with Stemming:", accuracy_score(y_test, y_pred_s))
print("Accuracy with Lemmatization:", accuracy_score(y_test, y_pred_l))

# -------------------------------
# Step 6: Show Predictions
# -------------------------------
print("\nPredictions with Stemming:")
for email, pred in zip(corpus, model_stem.predict(X_stem)):
    print(f"Email: {email}\nPredicted: {'Spam (1)' if pred == 1 else 'Not Spam (0)'}\n")

print("Predictions with Lemmatization:")
for email, pred in zip(corpus, model_lemma.predict(X_lemma)):
    print(f"Email: {email}\nPredicted: {'Spam (1)' if pred == 1 else 'Not Spam (0)'}\n")