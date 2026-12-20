"""Explainable local knowledge retrieval, comparison and abstention."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from math import log, sqrt
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
DEFAULT_KB = ROOT / "data" / "knowledge.json"
DEFAULT_QUESTIONS = ROOT / "data" / "questions.json"
STOP = set("a an and are as at be by for from how i in is it me of on or the to with what where which your de da do das dos e em no na nos nas o os um uma com para pelo pela por que qual como esta are after before during".split())
MODES = ("bm25", "vector")
THRESHOLDS = {"bm25": 1.0, "vector": 0.12}


def normalize(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", normalize(text)) if len(t) > 1 and t not in STOP]


def features(text: str) -> Counter:
    """Sparse word and character trigram counts. No learned language model."""
    result = Counter()
    for word in tokens(text):
        result["w:" + word] += 2
        padded = "^" + word + "$"
        for i in range(len(padded) - 2):
            result["c:" + padded[i:i+3]] += 1
    return result


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    category: str
    tags: str
    body: str

    @property
    def index_text(self) -> str:
        return " ".join((self.title, self.title, self.tags, self.body))


def load_documents(path: Path = DEFAULT_KB) -> list[Document]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not 1 <= len(raw) <= 5000:
        raise ValueError("Knowledge base must be a list containing 1–5000 documents")
    documents = []
    seen = set()
    for item in raw:
        fields = ("id", "title", "category", "tags", "body")
        if not isinstance(item, dict) or any(
            not isinstance(item.get(key), str) or not item[key].strip() or len(item[key]) > 16000 for key in fields
        ):
            raise ValueError("Every source needs id, title, category, tags and body strings")
        if item["id"] in seen:
            raise ValueError("Duplicate source ID")
        seen.add(item["id"])
        documents.append(Document(*(item[key] for key in fields)))
    return documents


class KnowledgeIndex:
    def __init__(self, docs: list[Document]):
        if not docs:
            raise ValueError("At least one document required")
        self.docs = docs
        self.word_counts = [Counter(tokens(d.index_text)) for d in docs]
        self.lengths = [sum(c.values()) for c in self.word_counts]
        self.avg_len = sum(self.lengths) / len(self.lengths) or 1
        self.word_df = Counter(word for c in self.word_counts for word in c)
        base_features = [features(d.index_text) for d in docs]
        self.feature_df = Counter(f for c in base_features for f in c)
        self.vectors = [self.make_vector(c) for c in base_features]

    def make_vector(self, counts: Counter) -> dict[str, float]:
        raw = {f: (1 + log(n)) * (1 + log((len(self.docs) + 1) / (self.feature_df[f] + 1)))
               for f, n in counts.items() if f in self.feature_df}
        norm = sqrt(sum(v * v for v in raw.values()))
        return {f: v / norm for f, v in raw.items()} if norm else {}

    def bm25(self, query: str) -> list[tuple[float, Document]]:
        query_words = set(tokens(query))
        results = []
        n, k1, b = len(self.docs), 1.2, 0.75
        for doc, counts, length in zip(self.docs, self.word_counts, self.lengths):
            score = 0.0
            for word in query_words:
                tf = counts[word]
                if tf:
                    idf = log(1 + (n - self.word_df[word] + 0.5) / (self.word_df[word] + 0.5))
                    score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / self.avg_len))
            results.append((score, doc))
        return results

    def vector(self, query: str) -> list[tuple[float, Document]]:
        q = self.make_vector(features(query))
        # Mantenha a penalização por termos fora do vocabulário para reduzir falsos positivos.
        all_q = features(query)
        known_fraction = sum(weight for feature, weight in all_q.items() if feature in self.feature_df)
        total = sum(all_q.values()) or 1
        scale = sqrt(known_fraction / total)
        return [(scale * sum(w * vector.get(f, 0.0) for f, w in q.items()), doc)
                for vector, doc in zip(self.vectors, self.docs)]

    def search(self, query: str, mode: str = "vector", top_k: int = 3) -> dict:
        if mode not in MODES:
            raise ValueError("Unsupported retrieval mode")
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= 500:
            raise ValueError("Query must contain 1–500 characters")
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError("top_k must be 1–10")
        results = getattr(self, mode)(query)
        results.sort(key=lambda item: (-item[0], item[1].id))
        accepted = [dict(id=doc.id, title=doc.title, category=doc.category,
                         score=round(score, 4), excerpt=doc.body)
                    for score, doc in results[:top_k] if score >= THRESHOLDS[mode]]
        if not accepted:
            return {"mode": mode, "threshold": THRESHOLDS[mode], "abstained": True, "sources": [],
                    "answer": "No source meets the relevance threshold. Ask a human specialist or refine the question."}
        first = accepted[0]
        return {"mode": mode, "threshold": THRESHOLDS[mode], "abstained": False, "sources": accepted,
                "answer": first["excerpt"], "answer_source": first["id"]}


def evaluate(index: KnowledgeIndex, questions: list[dict], mode: str) -> dict:
    if not isinstance(questions, list) or not questions:
        raise ValueError("Expected a nonempty labeled question list")
    known_docs = {d.id for d in index.docs}
    if any(not isinstance(q, dict) or "question" not in q or "expected" not in q
           or (q["expected"] is not None
               and (not isinstance(q["expected"], str) or q["expected"] not in known_docs))
           for q in questions):
        raise ValueError("Each question must have a question string and expected source ID or null")
    answerable = rank1 = rank3 = unanswerable = rejected = answered = unsupported_answers = 0
    details = []
    for q in questions:
        result = index.search(q["question"], mode=mode)
        expected = q["expected"]
        retrieved = [s["id"] for s in result["sources"]]
        if expected is None:
            unanswerable += 1
            rejected += int(result["abstained"])
            unsupported_answers += int(not result["abstained"])
        else:
            answerable += 1
            rank1 += int(bool(retrieved) and retrieved[0] == expected)
            rank3 += int(expected in retrieved)
        answered += int(not result["abstained"])
        details.append({"question": q["question"], "expected": expected, "top_sources": retrieved,
                        "abstained": result["abstained"]})
    ratio = lambda count, denominator: round(count / denominator, 4) if denominator else None
    return {"method": mode, "questions": len(questions), "answerable": answerable,
            "unanswerable": unanswerable, "top1_correct": rank1, "recall_at_3_count": rank3,
            "top1_accuracy": ratio(rank1, answerable), "recall_at_3": ratio(rank3, answerable),
            "unanswerable_abstained": rejected, "abstention_recall": ratio(rejected, unanswerable),
            "unsupported_answers": unsupported_answers, "answered": answered, "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, default=DEFAULT_KB)
    sub = parser.add_subparsers(dest="command", required=True)
    search_parser = sub.add_parser("search", help="Retrieve grounded answer + sources")
    search_parser.add_argument("query")
    search_parser.add_argument("--mode", choices=MODES, default="vector")
    search_parser.add_argument("--top-k", type=int, default=3)
    benchmark = sub.add_parser("benchmark", help="Evaluate both retrieval methods")
    benchmark.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    benchmark.add_argument("--details", action="store_true")
    args = parser.parse_args()
    try:
        index = KnowledgeIndex(load_documents(args.knowledge))
        if args.command == "search":
            result = index.search(args.query, args.mode, args.top_k)
        else:
            questions = json.loads(args.questions.read_text(encoding="utf-8"))
            result = [evaluate(index, questions, mode) for mode in MODES]
            if not args.details:
                for row in result:
                    del row["details"]
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
