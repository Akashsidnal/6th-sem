# import re
# from collections import Counter

# def analyze_text(text):
#     # Convert to lowercase
#     cleaned_text = text.lower()

#     # Extract words
#     words = re.findall(r'\b\w+\b', cleaned_text)
#     word_count = len(words)

#     # Split sentences
#     sentences = re.split(r'[.!?]+', text)
#     sentences = [s for s in sentences if s.strip()]
#     sentence_count = len(sentences)

#     # Character counts
#     char_count = len(text)
#     char_count_no_spaces = len(text.replace(" ", ""))

#     # Most common words
#     common_words = Counter(words).most_common(5)

#     return {
#         "Word Count": word_count,
#         "Sentence Count": sentence_count,
#         "Character Count": char_count,
#         "Character Count (No Spaces)": char_count_no_spaces,
#         "Most Common Words": common_words
#     }


# if __name__ == "__main__":
#     text = input("Enter your text:\n")

#     result = analyze_text(text)

#     print("\n--- Text Analysis ---")
#     for key, value in result.items():
#         print(f"{key}: {value}")


#TASK1
# import re

# def tokenize(text):
#     # Convert to lowercase (optional but useful)
#     text = text.lower()
    
#     # Extract words (removes punctuation automatically)
#     words = re.findall(r'\b\w+\b', text)
    
#     return words


# # Example usage
# sentence = "Hello, world! This is a test."
# tokens = tokenize(sentence)

# print(tokens)

#TASK2
import re

def tokenize(text):
    return set(re.findall(r'\b\w+\b', text.lower()))

def sentence_similarity(sent1, sent2):
    words1 = tokenize(sent1)
    words2 = tokenize(sent2)

    # Find common words
    common_words = words1.intersection(words2)

    # Similarity score (Jaccard similarity)
    similarity = len(common_words) / len(words1.union(words2))

    return similarity


# Example usage
s1 = "I love machine learning"
s2 = "I love learning AI"

score = sentence_similarity(s1, s2)
print("Similarity:", score)
