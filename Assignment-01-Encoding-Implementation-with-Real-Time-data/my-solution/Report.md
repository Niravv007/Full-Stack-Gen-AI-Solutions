# Text Feature Engineering Assignment — Report

## Observations & Conclusions

### Dataset
- **109 product reviews** (55 positive, 54 negative) collected in a balanced CSV format, simulating real Flipkart/Amazon reviews scraped via Selenium/BeautifulSoup.

---

### Task 1 – Preprocessing
Preprocessing reduced noise significantly. Lowercasing, punctuation removal, and stopword removal together eliminated ~40% of tokens. Lemmatization further consolidated word forms (e.g., *working* → *work*, *packaged* → *packag*). The final vocabulary contained **415 unique tokens**.

---

### Task 2 – Vocabulary
The most frequent words were **product (46), quality (28), great (21), price (16)**. These high-frequency words are domain-generic and appear equally in positive and negative reviews, making them poor discriminators — which is exactly why TF-IDF down-weights them.

---

### Task 3 – Feature Engineering

| Method | Shape | Values | Key Property |
|--------|-------|--------|--------------|
| OHE | (109, 415) | 0 or 1 | Binary presence only |
| BoW | (109, 415) | Integer counts | Captures frequency |
| TF-IDF | (109, 415) | 0.0–1.0 floats | Penalises common words |

All three representations yielded matrices of the same shape since vocabulary size ≤ 500 (CountVectorizer cap). OHE is the coarsest — it ignores how many times a word occurs. BoW improves on this by counting occurrences. TF-IDF is the most nuanced, rewarding words that are frequent in one document but rare across the corpus.

---

### Task 4 – Comparison Analysis
TF-IDF assigned near-zero weight to *product*, *good*, *quality*, and *use* because they appear in almost every review (IDF ≈ 0). Distinctive words like *outstanding*, *brilliant*, and *defective* appeared in only a few reviews, receiving significantly higher IDF — making them strong sentiment signals.

---

### Task 5 – Sparse Matrix Analysis
All three matrices showed **≈97.9% sparsity** (zero values). For a 109 × 415 matrix, this is manageable. However, at production scale (1M docs × 100K vocabulary), a dense matrix would require **~400 GB RAM**. Solutions: CSR sparse format (stores only non-zero indices), dimensionality reduction (SVD/LSA), or dense embeddings (Word2Vec, BERT).

---

### Task 6 – Real-world Limitations

**BoW semantic gap:** "The product is excellent" and "The product is wonderful" share no overlapping non-stopwords in BoW, yet express identical meaning. BoW also loses word order — "not good" ≠ "good" conceptually, but can overlap heavily in BoW.

**TF-IDF industry use:** Best for search engines, document retrieval, and classification when domain vocabulary is stable. Fails with out-of-vocabulary words, multilingual text, and negation handling.

---

### Task 7 – Sentiment Classification Results

| Model | Features | Accuracy |
|-------|----------|----------|
| Logistic Regression | BoW | **95.45%** |
| Logistic Regression | TF-IDF | 90.91% |
| Naive Bayes | BoW | 90.91% |
| Naive Bayes | TF-IDF | 77.27% |

**Key finding:** Logistic Regression with BoW achieved the best accuracy (95.45%). This is somewhat unexpected — typically TF-IDF outperforms BoW — but on a small, clean, balanced dataset with clear sentiment vocabulary, raw word counts provided slightly more signal than weighted scores. Naive Bayes with TF-IDF performed worst because Naive Bayes is designed for count-based (integer) features, and TF-IDF's continuous floats reduce its probabilistic advantage.

---

### Conclusion
For text classification tasks, TF-IDF is generally the recommended baseline due to its ability to suppress noise from common words. However, model choice matters equally — Logistic Regression consistently outperformed Naive Bayes here. For production systems or semantic tasks, moving beyond bag-of-words representations to dense embeddings (Word2Vec, BERT) is strongly recommended.
