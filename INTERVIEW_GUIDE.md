# Technical interview / Guia de aprendizagem

1. Run a query "HTTP 429" with both modes; explain source scores and why their scales differ.
2. Run "printng device queu stalled"; inspect how trigrams preserve partial word overlap despite misspellings.
3. Search an unrelated question and inspect the explicit abstention.
4. Run the benchmark with --details. Find false positives: legal signature, toner and gateway configuration questions are not answered by the corresponding KB despite lexical similarity.
5. Add a fictional reviewed article and independently labeled questions. Recompute metrics without changing thresholds on the evaluation set.

**What is BM25?** A term-based relevance function that combines frequency saturation, inverse document frequency and document length normalization.

**What does the vector approach do?** Builds sparse weighted vectors of normalized words and character trigrams, uses TF-IDF and unit-normalized cosine similarity, then penalizes unknown feature mass. It is not a neural or semantic embedding.

**Why does grounding not imply correctness?** The answer is copied verbatim from the most relevant-looking source; it can thus be real source text but unrelated to the actual question. Relevance and answerability must be evaluated separately.

**How are metrics calculated?** Rank-one correctness = answerable questions where expected source is top result / answerable questions. Recall@3 = expected source among accepted top three / answerable questions. Abstention recall = correctly rejected unanswerable questions / all unanswerable questions.

**What was validated?** Twelve automated tests, a 32-question synthetic benchmark, no performance or production validation. A held-out corpus with human labels is still required.

**What would a production architecture need?** Authenticated query and ingestion services, document authorization, source revision tracking, data governance, quality evaluation, secure logging, rate limits and an independent security assessment.

Honest CV bullet: "AI-assisted local knowledge-retrieval prototype comparing BM25 and sparse TF-IDF cosine, returning inspectable source passages and measuring retrieval and abstention on synthetic labeled questions." Use after independently reviewing the code.
