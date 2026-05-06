import re
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, ndcg_score)
from scipy.sparse import hstack

# ── 1. Load dataset ───────────────────────────────────────────────────────────
print("Loading dataset...")
ds = load_dataset("AzharAli05/Resume-Screening-Dataset")
df_all = ds["train"].to_pandas()
print(f"Columns: {df_all.columns.tolist()}")
print(f"Total rows: {len(df_all)}")

# Manual 80/20 split (stratified by decision label)
from sklearn.model_selection import train_test_split
train_df, test_df = train_test_split(df_all, test_size=0.2, random_state=42,
                                     stratify=df_all["Decision"])

# ── 2. Preprocessing ──────────────────────────────────────────────────────────
def preprocess(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

for df in (train_df, test_df):
    df["resume_clean"]   = df["Resume"].apply(preprocess)
    df["jd_clean"]       = df["Job_Description"].apply(preprocess)
    df["combined_clean"] = df["resume_clean"] + " " + df["jd_clean"]
    df["label"] = (df["Decision"].str.lower().str.strip() == "select").astype(int)

y_train = train_df["label"].values
y_test  = test_df["label"].values

# ── 3. Bag-of-Words vectorisers ───────────────────────────────────────────────
bow_resume = CountVectorizer(stop_words="english", max_features=20_000)
X_train_res = bow_resume.fit_transform(train_df["resume_clean"])
X_test_res  = bow_resume.transform(test_df["resume_clean"])

bow_combined = CountVectorizer(stop_words="english", max_features=30_000)
X_train_comb = bow_combined.fit_transform(train_df["combined_clean"])
X_test_comb  = bow_combined.transform(test_df["combined_clean"])

# ── 4. Ranking helpers ────────────────────────────────────────────────────────
def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int = 10) -> float:
    top_k = np.argsort(scores)[::-1][:k]
    return y_true[top_k].mean()

def ndcg_at_k(y_true: np.ndarray, scores: np.ndarray, k: int = 10) -> float:
    return ndcg_score(y_true.reshape(1, -1), scores.reshape(1, -1), k=k)

def ranking_metrics(y_true, probs, label="", k=10):
    p_at_k = precision_at_k(y_true, probs, k)
    ndcg   = ndcg_at_k(y_true, probs, k)
    print(f"  [{label}] Precision@{k}: {p_at_k:.4f} | NDCG@{k}: {ndcg:.4f}")

# ── 5. Evaluation helper ──────────────────────────────────────────────────────
def evaluate(name, model, X_test, y_test, k=10):
    preds  = model.predict(X_test)
    probs  = model.predict_proba(X_test)[:, 1]
    print(f"\n{'='*60}")
    print(f"Model: {name}")
    print(f"  Accuracy : {accuracy_score(y_test, preds):.4f}")
    print(f"  Precision: {precision_score(y_test, preds):.4f}")
    print(f"  Recall   : {recall_score(y_test, preds):.4f}")
    print(f"  F1-Score : {f1_score(y_test, preds):.4f}")
    ranking_metrics(y_test, probs, name, k=k)
    return probs

# ── 6. Model 1 – BoW(resume) + Multinomial Naive Bayes ───────────────────────
mnb_resume = MultinomialNB()
mnb_resume.fit(X_train_res, y_train)
evaluate("BoW(resume) + Naive Bayes", mnb_resume, X_test_res, y_test)

# ── 7. Model 2 – BoW(resume + JD) + Multinomial Naive Bayes ─────────────────
mnb_comb = MultinomialNB()
mnb_comb.fit(X_train_comb, y_train)
evaluate("BoW(resume+JD) + Naive Bayes", mnb_comb, X_test_comb, y_test)

# ── 8. Model 3 – BoW(resume + JD) + Logistic Regression ─────────────────────
lr = LogisticRegression(max_iter=5000, C=1.0, solver="saga", n_jobs=-1)
lr.fit(X_train_comb, y_train)
evaluate("BoW(resume+JD) + Logistic Regression", lr, X_test_comb, y_test)

# ── 9. Model 4 – BoW(resume + JD) + Random Forest ───────────────────────────
rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
rf.fit(X_train_comb, y_train)
evaluate("BoW(resume+JD) + Random Forest", rf, X_test_comb, y_test)

# ── 10. Per-job ranking demo (using best model: Logistic Regression) ──────────
print(f"\n{'='*60}")
print("Per-job Precision@5 and NDCG@5 (Logistic Regression):")
test_df["score"] = lr.predict_proba(X_test_comb)[:, 1]
per_job = []
for role, grp in test_df.groupby("Role"):
    if len(grp) < 5:
        continue
    p5   = precision_at_k(grp["label"].values, grp["score"].values, k=5)
    n5   = ndcg_at_k(grp["label"].values, grp["score"].values, k=5)
    per_job.append({"role": role, "P@5": p5, "NDCG@5": n5, "n": len(grp)})

per_job_df = pd.DataFrame(per_job).sort_values("NDCG@5", ascending=False)
with pd.option_context("display.max_rows", None, "display.width", 120):
    print(per_job_df.to_string(index=False))
print(f"\nMean P@5  : {per_job_df['P@5'].mean():.4f}")
print(f"Mean NDCG@5: {per_job_df['NDCG@5'].mean():.4f}")
