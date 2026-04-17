import re
import math
from collections import Counter

# Common English stop words
STOP_WORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
    'dare', 'ought', 'used', 'it', 'its', 'this', 'that', 'these', 'those',
    'i', 'you', 'he', 'she', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
    'my', 'your', 'his', 'our', 'their', 'what', 'which', 'who', 'whom',
    'when', 'where', 'why', 'how', 'all', 'each', 'every', 'both', 'few',
    'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only',
    'own', 'same', 'so', 'than', 'too', 'very', 'just', 'also', 'now', 'as'
}

# Simple lemmatization rules (suffix stripping)
LEMMA_RULES = [
    (r'ies$', 'y'),      # studies -> study
    (r'ves$', 'f'),      # leaves -> leaf
    (r'ing$', ''),       # running -> runn (then cleaned)
    (r'ed$', ''),        # walked -> walk
    (r'ly$', ''),        # quickly -> quick
    (r'ment$', ''),      # development -> develop
    (r'ness$', ''),      # happiness -> happi
    (r'tion$', ''),      # creation -> crea
    (r'sion$', ''),      # decision -> deci
    (r'ous$', ''),       # dangerous -> danger
    (r'ive$', ''),       # creative -> creat
    (r'able$', ''),      # readable -> read
    (r'ible$', ''),      # visible -> vis
    (r'er$', ''),        # faster -> fast
    (r'est$', ''),       # fastest -> fast
    (r's$', ''),         # cats -> cat
]

# Irregular word mappings
IRREGULAR_WORDS = {
    'better': 'good', 'best': 'good', 'worse': 'bad', 'worst': 'bad',
    'went': 'go', 'gone': 'go', 'goes': 'go', 'going': 'go',
    'was': 'be', 'were': 'be', 'been': 'be', 'being': 'be', 'am': 'be',
    'had': 'have', 'has': 'have', 'having': 'have',
    'did': 'do', 'does': 'do', 'doing': 'do', 'done': 'do',
    'said': 'say', 'says': 'say', 'saying': 'say',
    'made': 'make', 'makes': 'make', 'making': 'make',
    'took': 'take', 'taken': 'take', 'takes': 'take', 'taking': 'take',
    'came': 'come', 'comes': 'come', 'coming': 'come',
    'saw': 'see', 'seen': 'see', 'sees': 'see', 'seeing': 'see',
    'knew': 'know', 'known': 'know', 'knows': 'know', 'knowing': 'know',
    'thought': 'think', 'thinks': 'think', 'thinking': 'think',
    'gave': 'give', 'given': 'give', 'gives': 'give', 'giving': 'give',
    'found': 'find', 'finds': 'find', 'finding': 'find',
    'told': 'tell', 'tells': 'tell', 'telling': 'tell',
    'became': 'become', 'becomes': 'become', 'becoming': 'become',
    'began': 'begin', 'begun': 'begin', 'begins': 'begin',
    'wrote': 'write', 'written': 'write', 'writes': 'write',
    'children': 'child', 'men': 'man', 'women': 'woman',
    'people': 'person', 'feet': 'foot', 'teeth': 'tooth',
    'mice': 'mouse', 'geese': 'goose', 'oxen': 'ox',
}


def clean_text(text: str) -> str:
    """Remove special characters, normalize whitespace, lowercase."""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)  # Keep only letters and spaces
    text = re.sub(r'\s+', ' ', text)        # Normalize whitespace
    return text.strip()


def lemmatize(word: str) -> str:
    """Apply simple lemmatization using rules and irregular mappings."""
    if word in IRREGULAR_WORDS:
        return IRREGULAR_WORDS[word]
    
    original = word
    for pattern, replacement in LEMMA_RULES:
        if re.search(pattern, word) and len(word) > 4:
            word = re.sub(pattern, replacement, word)
            break
    
    # Ensure minimum word length after lemmatization
    return word if len(word) >= 3 else original


def preprocess(text: str) -> list[str]:
    """Full preprocessing pipeline: clean, tokenize, remove stops, lemmatize."""
    cleaned = clean_text(text)
    tokens = cleaned.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) >= 2]
    tokens = [lemmatize(t) for t in tokens]
    return tokens


def build_bow(tokens: list[str]) -> Counter:
    """Build Bag of Words frequency vector."""
    return Counter(tokens)


def cosine_similarity(bow1: Counter, bow2: Counter) -> float:
    """Calculate cosine similarity between two BoW vectors."""
    if not bow1 or not bow2:
        return 0.0
    
    # Get all unique terms
    all_terms = set(bow1.keys()) | set(bow2.keys())
    
    # Calculate dot product and magnitudes
    dot_product = sum(bow1.get(term, 0) * bow2.get(term, 0) for term in all_terms)
    magnitude1 = math.sqrt(sum(v ** 2 for v in bow1.values()))
    magnitude2 = math.sqrt(sum(v ** 2 for v in bow2.values()))
    
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    
    return dot_product / (magnitude1 * magnitude2)


def keyword_coverage(student_bow: Counter, model_bow: Counter) -> float:
    """Calculate what fraction of model answer keywords appear in student answer."""
    if not model_bow:
        return 0.0
    
    matched = sum(1 for term in model_bow if term in student_bow)
    return matched / len(model_bow)


class AnswerEvaluator:
    """Evaluates student answers against model answers."""
    
    def __init__(self, similarity_weight: float = 0.6, coverage_weight: float = 0.4):
        self.similarity_weight = similarity_weight
        self.coverage_weight = coverage_weight
    
    def evaluate(self, student_answer: str, model_answer: str) -> dict:
        """
        Evaluate a student answer against the model answer.
        
        Returns dict with scores and detailed breakdown.
        """
        # Preprocess both answers
        student_tokens = preprocess(student_answer)
        model_tokens = preprocess(model_answer)
        
        # Build BoW vectors
        student_bow = build_bow(student_tokens)
        model_bow = build_bow(model_tokens)
        
        # Calculate metrics
        similarity = cosine_similarity(student_bow, model_bow)
        coverage = keyword_coverage(student_bow, model_bow)
        
        # Combined score
        final_score = (
            self.similarity_weight * similarity +
            self.coverage_weight * coverage
        )
        
        # Determine grade
        grade = self._score_to_grade(final_score)
        
        # Find matched and missing keywords
        matched_keywords = [t for t in model_bow if t in student_bow]
        missing_keywords = [t for t in model_bow if t not in student_bow]
        
        return {
            'final_score': round(final_score * 100, 1),
            'grade': grade,
            'cosine_similarity': round(similarity * 100, 1),
            'keyword_coverage': round(coverage * 100, 1),
            'student_tokens': student_tokens,
            'model_tokens': model_tokens,
            'matched_keywords': matched_keywords,
            'missing_keywords': missing_keywords[:10],  # Top 10 missing
        }
    
    def _score_to_grade(self, score: float) -> str:
        """Convert numeric score to letter grade."""
        if score >= 0.9:
            return 'A'
        elif score >= 0.8:
            return 'B'
        elif score >= 0.7:
            return 'C'
        elif score >= 0.6:
            return 'D'
        else:
            return 'F'
    
    def batch_evaluate(self, submissions: list[dict]) -> list[dict]:
        """
        Evaluate multiple submissions.
        
        Each submission should have 'student_answer' and 'model_answer' keys.
        Optionally include 'student_id' and 'question_id'.
        """
        results = []
        for sub in submissions:
            result = self.evaluate(sub['student_answer'], sub['model_answer'])
            result['student_id'] = sub.get('student_id', 'unknown')
            result['question_id'] = sub.get('question_id', 'unknown')
            results.append(result)
        return results
    
    def generate_report(self, result: dict) -> str:
        """Generate a human-readable evaluation report."""
        report = f"""
═══════════════════════════════════════════════════
              ANSWER EVALUATION REPORT
═══════════════════════════════════════════════════

  Final Score:  {result['final_score']}%  (Grade: {result['grade']})

───────────────────────────────────────────────────
  SCORE BREAKDOWN
───────────────────────────────────────────────────
  • Cosine Similarity:   {result['cosine_similarity']}%
  • Keyword Coverage:    {result['keyword_coverage']}%

───────────────────────────────────────────────────
  KEYWORD ANALYSIS
───────────────────────────────────────────────────
  ✓ Matched:  {', '.join(result['matched_keywords'][:8]) or 'None'}
  ✗ Missing:  {', '.join(result['missing_keywords'][:8]) or 'None'}

═══════════════════════════════════════════════════
"""
        return report


# --- Demo Usage ---

if __name__ == '__main__':
    evaluator = AnswerEvaluator()
    
    # Example: Biology question
    model = """
    Photosynthesis is the process by which plants convert light energy into 
    chemical energy. It occurs in the chloroplasts, specifically using chlorophyll 
    to absorb sunlight. The process takes carbon dioxide from the air and water 
    from the soil, producing glucose and releasing oxygen as a byproduct. 
    The light-dependent reactions occur in the thylakoid membranes, while the 
    Calvin cycle takes place in the stroma.
    """
    
    student_good = """
    Photosynthesis converts light energy to chemical energy in plants. This happens 
    in chloroplasts where chlorophyll absorbs light. Plants take in carbon dioxide 
    and water to make glucose, and they release oxygen. The light reactions happen 
    in thylakoids and the Calvin cycle occurs in the stroma.
    """
    
    student_partial = """
    Plants use photosynthesis to make food. They need sunlight and water. 
    The leaves are green because of chlorophyll. Oxygen is produced during 
    this process.
    """
    
    student_poor = """
    Plants grow when they get water and sunshine. They have roots that 
    absorb nutrients from the soil. Photosynthesis happens in leaves.
    """
    
    print("=" * 60)
    print("ACADEMIC ANSWER EVALUATION SYSTEM - DEMO")
    print("=" * 60)
    
    for label, answer in [
        ("Good Answer", student_good),
        ("Partial Answer", student_partial),
        ("Poor Answer", student_poor)
    ]:
        print(f"\n>>> Evaluating: {label}")
        result = evaluator.evaluate(answer, model)
        print(evaluator.generate_report(result))