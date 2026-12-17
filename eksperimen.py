import csv
import html
import itertools
import re
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

SEED = 42
PATH = sys.argv[1] if len(sys.argv) > 1 else "dataset/modified_elektronik.csv"
LABELS = ["Negative", "Positive"]   # kelas Neutral sengaja dibuang


# ---------------------------------------------------------------- 1. LOAD DATA
def load_data(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter=";")
        next(reader)  # header
        for p in reader:
            while p and p[-1].strip() == "":
                p.pop()
            if len(p) < 5:
                continue
            # kolom: name;category;review;rating;target
            # review bisa mengandung ';', jadi gabungkan bagian tengah
            rows.append((p[0], p[1], ";".join(p[2:-2]), p[-2], p[-1].strip()))
    df = pd.DataFrame(rows, columns=["name", "category", "review", "rating", "target"])

    n_neutral = (df["target"] == "Neutral").sum()
    print(f"Ulasan Neutral dibuang: {n_neutral}")

    df = df[df["target"].isin(LABELS)].copy()   # hanya Negative & Positive
    df["review"] = df["review"].astype(str).str.strip()
    df = df[df["review"].str.len() > 0]
    return df


# ---------------------------------------------------------------- 2. PREPROCESS
SLANG = {
    "bgs": "bagus",
    "bgt": "banget",
    "jlk": "jelek",
    "ga": "tidak",
    "gak": "tidak",
    "ngga": "tidak",
    "nggak": "tidak",
    "tdk": "tidak",
    "gk": "tidak",
    "g": "tidak",
    "blm": "belum",
    "belom": "belum",
    "sdh": "sudah",
    "udah": "sudah",
    "lelet": "lambat",
    "lemot": "lambat",
    "busuk": "buruk",
    "mantab": "bagus",
    "mantap": "bagus",
    "mantul": "bagus",
    "recomended": "rekomendasi",
    "recommended": "rekomendasi",
    "rekomen": "rekomendasi",
    "kwalitas": "kualitas",
    "pesen": "pesan",
    "sampe": "sampai",
    "nyampe": "sampai",
    "bs": "bisa",
    "dgn": "dengan",
    "yg": "yang",
    "tp": "tapi",
    "krn": "karena",
    "brg": "barang",
    "sy": "saya",
    "utk": "untuk",
    "dr": "dari",
    "jg": "juga",
    "cpt": "cepat",
    "mksh": "terima kasih",
    "makasih": "terima kasih",
    "thx": "terima kasih",
}

# stopword ringkas; kata negasi (tidak, belum, kurang, bukan) SENGAJA dipertahankan
STOPWORDS = set("""
yang dan di ke dari ini itu untuk pada dengan atau juga ada saya aku kami kita
nya sih dong deh lah kok pun adalah akan oleh agar sebagai dalam
""".split())


def clean_text(text, remove_stop=False):
    if text is None:
        return ""
    cleaned = html.unescape(str(text)).lower()
    cleaned = re.sub(r"(.)\1{2,}", r"\1\1", cleaned)   # 'bagusssss' -> 'baguss'
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    tokens = [SLANG.get(tok, tok) for tok in cleaned.split()]
    tokens = " ".join(tokens).split()
    if remove_stop:
        tokens = [tok for tok in tokens if tok not in STOPWORDS]
    return " ".join(tokens)


# ---------------------------------------------------------------- 3. EVALUASI
def evaluate(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision(macro)": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall(macro)": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1(macro)": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def plot_cm(y_true, y_pred, title, fname):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABELS, yticklabels=LABELS)
    plt.title(title)
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()


def make_models():
    """Hanya 2 model: Naive Bayes dan Linear SVM."""
    return {
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "Linear SVM": LinearSVC(class_weight="balanced", C=0.5, random_state=SEED),
    }


def top_terms(model, vec, n=10):
    """Kata paling berpengaruh per kelas (biner), untuk SVM maupun Naive Bayes."""
    terms = np.array(vec.get_feature_names_out())
    classes = list(model.classes_)           # ['Negative', 'Positive']
    if hasattr(model, "coef_"):               # Linear SVM: 1 baris bobot
        score = model.coef_[0]                # positif -> kelas classes[1]
    else:                                     # Naive Bayes: selisih log-probabilitas
        score = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    pos = terms[np.argsort(score)[-n:][::-1]]
    neg = terms[np.argsort(score)[:n]]
    return {classes[1]: pos, classes[0]: neg}


# ---------------------------------------------------------------- 4. MAIN
def main():
    df = load_data(PATH)
    n_raw = len(df)
    df = df.drop_duplicates(subset="review").reset_index(drop=True)
    print(f"Data berlabel (biner): {n_raw} | setelah hapus duplikat: {len(df)}")
    print(df["target"].value_counts(), "\n")

    # split stratified 80:20 (dilakukan pada teks mentah)
    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df["target"], random_state=SEED)

    results = []
    best = {"f1": -1}

    # skenario fitur: (ngram, stopword)
    feature_scenarios = list(itertools.product([(1, 1), (1, 2)], [False, True]))

    for ngram, stop in feature_scenarios:
        Xtr_txt = train_df["review"].apply(lambda t: clean_text(t, stop))
        Xte_txt = test_df["review"].apply(lambda t: clean_text(t, stop))

        vec = TfidfVectorizer(ngram_range=ngram, max_features=10000,
                              min_df=2, sublinear_tf=True)
        Xtr = vec.fit_transform(Xtr_txt)
        Xte = vec.transform(Xte_txt)

        for name, model in make_models().items():
            model.fit(Xtr, train_df["target"])
            ytr_pred = model.predict(Xtr)
            yte_pred = model.predict(Xte)

            m = evaluate(test_df["target"], yte_pred)
            m["Train Acc"] = accuracy_score(train_df["target"], ytr_pred)
            m.update({"Model": name,
                      "N-gram": f"{ngram[0]}-{ngram[1]}",
                      "Stopword": "Ya" if stop else "Tidak"})
            results.append(m)

            if m["F1(macro)"] > best["f1"]:
                best = {"f1": m["F1(macro)"], "model": model, "vec": vec,
                        "stop": stop, "name": name, "ngram": ngram,
                        "pred": yte_pred}

    res = pd.DataFrame(results)[["Model", "N-gram", "Stopword", "Train Acc",
                                 "Accuracy", "Precision(macro)", "Recall(macro)",
                                 "F1(macro)"]].round(4)
    res = res.sort_values("F1(macro)", ascending=False)
    print(res.to_string(index=False))
    res.to_csv("hasil_eksperimen.csv", index=False)

    print(f"\n=== MODEL TERBAIK: {best['name']} | ngram={best['ngram']} | "
          f"stopword={best['stop']} | F1 macro={best['f1']:.4f} ===")
    print(classification_report(test_df["target"], best["pred"],
                                labels=LABELS, zero_division=0))

    plot_cm(test_df["target"], best["pred"],
            f"Confusion Matrix - {best['name']}", "confusion_matrix_terbaik.png")

    joblib.dump({"model": best["model"], "vectorizer": best["vec"],
                 "remove_stop": best["stop"]}, "model_sentimen.joblib")

    # ----- Top kata berpengaruh -----
    for cls, words in top_terms(best["model"], best["vec"]).items():
        print(f"Kata teratas kelas {cls}: {', '.join(words)}")


# ---------------------------------------------------------------- PREDIKSI
def predict(text, path="model_sentimen.joblib"):
    d = joblib.load(path)
    vec = d["vectorizer"].transform([clean_text(text, d["remove_stop"])])
    return d["model"].predict(vec)[0]


if __name__ == "__main__":
    main()