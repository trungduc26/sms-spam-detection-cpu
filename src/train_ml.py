import time

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from common import SEED, class_weight_spam, load_splits, report_and_log, save_probs, seed_all

NB_ALPHAS = [0.01, 0.03, 0.1, 0.3, 1.0]
SVM_CS = [0.1, 0.3, 1.0, 3.0]


def spam_proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def run_naive_bayes(Xtr, ytr, Xva, yva):
    best = (-1.0, None)
    for alpha in NB_ALPHAS:
        model = MultinomialNB(alpha=alpha).fit(Xtr, ytr)
        score = average_precision_score(yva, spam_proba(model, Xva))
        if score > best[0]:
            best = (score, alpha)
    print(f"[NaiveBayes] alpha={best[1]} (val PR-AUC={best[0]:.4f})")
    return MultinomialNB(alpha=best[1]).fit(Xtr, ytr)


def run_svm(Xtr, ytr, Xva, yva):
    w = class_weight_spam(ytr)
    best = (-1.0, None)
    for c in SVM_CS:
        model = CalibratedClassifierCV(
            LinearSVC(C=c, class_weight={0: 1.0, 1: w}, random_state=SEED),
            method="sigmoid", cv=3,
        ).fit(Xtr, ytr)
        score = average_precision_score(yva, spam_proba(model, Xva))
        if score > best[0]:
            best = (score, c)
    print(f"[SVM] C={best[1]}, class_weight_spam={w:.2f} (val PR-AUC={best[0]:.4f})")
    return CalibratedClassifierCV(
        LinearSVC(C=best[1], class_weight={0: 1.0, 1: w}, random_state=SEED),
        method="sigmoid", cv=3,
    ).fit(Xtr, ytr)


def main() -> None:
    seed_all(SEED)
    train_df, val_df, test_df = load_splits()
    ytr, yva, yte = train_df["y"].to_numpy(), val_df["y"].to_numpy(), test_df["y"].to_numpy()

    for name, runner in [("NaiveBayes_TFIDF", run_naive_bayes), ("SVM_TFIDF", run_svm)]:
        t0 = time.perf_counter()
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        Xtr = vec.fit_transform(train_df["text_ml"])   # chỉ fit trên train
        Xva = vec.transform(val_df["text_ml"])
        model = runner(Xtr, ytr, Xva, yva)
        train_sec = time.perf_counter() - t0

        val_probs = spam_proba(model, Xva)
        t1 = time.perf_counter()
        test_probs = spam_proba(model, vec.transform(test_df["text_ml"]))
        infer_ms = (time.perf_counter() - t1) * 1000.0 / len(test_df)

        save_probs(name, val_probs, test_probs)
        report_and_log(name, yva, val_probs, yte, test_probs, train_sec, infer_ms)


if __name__ == "__main__":
    main()