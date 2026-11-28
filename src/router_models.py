import math
import re
from collections import Counter
import numpy as np
import pandas as pd


class CompactPreGenRouter:
    """Regularized TF-IDF + Structural Complexity Pre-Generation Router (zero extra LLM cost)."""

    def __init__(self, max_features=120, lr=0.3, epochs=600, l2=0.05, seed=42):
        self.max_features = max_features
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.vocab = {}
        self.idf = None
        self.num_mean = None
        self.num_std = None
        self.weights = None
        self.bias = 0.0

    @staticmethod
    def _tokenize(text):
        return re.findall(r"[a-z]+", text.lower())

    @staticmethod
    def _extract_structural_features(texts):
        feats = []
        for t in texts:
            char_len = len(t)
            words = t.split()
            word_len = len(words)
            sent_count = max(1, t.count(".") + t.count("?") + t.count("!"))
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)]
            num_count = len(nums)
            max_num_log = math.log10(max(nums) + 1.0) if nums else 0.0
            has_pct = 1.0 if ("%" in t or "/" in t or "percent" in t.lower() or "ratio" in t.lower() or "fraction" in t.lower()) else 0.0
            feats.append([char_len, word_len, sent_count, num_count, max_num_log, has_pct])
        return np.array(feats, dtype=np.float64)

    def _build_features(self, texts, fit=False):
        tokenized = [self._tokenize(t) for t in texts]
        n_docs = len(tokenized)

        if fit:
            doc_freq = Counter()
            for toks in tokenized:
                doc_freq.update(set(toks))
            most_common = doc_freq.most_common(self.max_features)
            self.vocab = {term: idx for idx, (term, _) in enumerate(most_common)}
            self.idf = np.array([
                math.log((1 + n_docs) / (1 + df)) + 1.0 for _, df in most_common
            ], dtype=np.float64)

        X_tfidf = np.zeros((n_docs, len(self.vocab)), dtype=np.float64)
        for row_idx, toks in enumerate(tokenized):
            counts = Counter(t for t in toks if t in self.vocab)
            for term, cnt in counts.items():
                col_idx = self.vocab[term]
                X_tfidf[row_idx, col_idx] = (1.0 + math.log(cnt)) * self.idf[col_idx]

        norms = np.linalg.norm(X_tfidf, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X_tfidf = X_tfidf / norms

        X_struct = self._extract_structural_features(texts)
        if fit:
            self.num_mean = X_struct.mean(axis=0, keepdims=True)
            self.num_std = X_struct.std(axis=0, keepdims=True) + 1e-8
        X_struct = (X_struct - self.num_mean) / self.num_std

        return np.hstack([X_tfidf, X_struct])

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -30, 30)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, texts, y):
        X = self._build_features(texts, fit=True)
        y = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X.shape

        rng = np.random.default_rng(self.seed)
        self.weights = rng.normal(0, 0.01, size=n_features)
        self.bias = 0.0

        for _ in range(self.epochs):
            preds = self._sigmoid(X @ self.weights + self.bias)
            error = preds - y
            grad_w = (X.T @ error) / n_samples + self.l2 * self.weights
            grad_b = float(np.mean(error))
            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b
        return self

    def predict_proba(self, texts):
        X = self._build_features(texts, fit=False)
        return self._sigmoid(X @ self.weights + self.bias)


class PostGenCascadeVerifier:
    """Inspects Small Model output signals (length, formatting, hedging, verbosity) to decide escalation."""

    def __init__(self, lr=0.4, epochs=800, l2=0.02, seed=42):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.mean = None
        self.std = None
        self.weights = None
        self.bias = 0.0

    @staticmethod
    def extract_output_signals(df_subset):
        feats = []
        for _, row in df_subset.iterrows():
            q = str(row["raw_query"])
            resp = str(row["small_response"])
            s_tok = float(row["small_tokens"])
            has_tag = 1.0 if "FINAL_ANSWER:" in resp else 0.0
            missing_pred = 1.0 if pd.isna(row["small_pred"]) else 0.0
            resp_len = len(resp)
            tok_per_char = s_tok / max(1.0, float(len(q)))
            line_count = resp.count("\n") + 1
            eq_count = resp.count("=")
            hedging = 1.0 if any(w in resp.lower() for w in ["wait", "however", "mistake", "recalculate", "check", "unsure"]) else 0.0
            feats.append([
                s_tok,
                has_tag,
                missing_pred,
                resp_len,
                tok_per_char,
                line_count,
                eq_count,
                hedging,
                float(len(q)),
            ])
        return np.array(feats, dtype=np.float64)

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -30, 30)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, df_train):
        X = self.extract_output_signals(df_train)
        self.mean = X.mean(axis=0, keepdims=True)
        self.std = X.std(axis=0, keepdims=True) + 1e-8
        X_norm = (X - self.mean) / self.std
        y = df_train["oracle_escalate"].to_numpy(dtype=np.float64)

        rng = np.random.default_rng(self.seed)
        self.weights = rng.normal(0, 0.01, size=X_norm.shape[1])
        self.bias = 0.0

        for _ in range(self.epochs):
            preds = self._sigmoid(X_norm @ self.weights + self.bias)
            error = preds - y
            grad_w = (X_norm.T @ error) / len(y) + self.l2 * self.weights
            grad_b = float(np.mean(error))
            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b
        return self

    def predict_proba(self, df_test):
        X = self.extract_output_signals(df_test)
        X_norm = (X - self.mean) / self.std
        return self._sigmoid(X_norm @ self.weights + self.bias)
