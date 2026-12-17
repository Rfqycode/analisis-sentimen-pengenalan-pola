import html
import io
import os
import re
from collections import Counter

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Analisis Sentimen Ulasan Produk", page_icon="💬", layout="wide")

st.title("Sistem Analisis Sentimen Ulasan Produk Elektronik")
st.write("Kelompok 9: Yusuful Mizan Syahputra, Alil Akbar, Muh Rifqy Asdar")
st.caption("Klasifikasi biner (Positif / Negatif) dengan Linear SVM dan Naive Bayes.")
st.markdown("---")

# ---------- preprocessing (harus sama dengan skrip eksperimen) ----------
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
STOPWORDS = set("""
yang dan di ke dari ini itu untuk pada dengan atau juga ada saya aku kami kita
nya sih dong deh lah kok pun adalah akan oleh agar sebagai dalam
""".split())

# kata umum yang tidak informatif saat menampilkan "kata keluhan teratas"
SKIP_WORDS = STOPWORDS | {"barang", "tidak", "sudah", "belum", "tapi", "karena",
                          "banget", "terima", "kasih", "saja", "aja", "dan", "ya",
                          "lagi", "mau", "bisa", "akan", "sama", "nya", "pas", "sampai"}

LABEL_ID = {"Positive": "Positif", "Negative": "Negatif"}
ORDER = ["Positif", "Negatif"]


def clean_text(text, remove_stop=False):
    if text is None:
        return ""
    cleaned = html.unescape(str(text)).lower()
    cleaned = re.sub(r"(.)\1{2,}", r"\1\1", cleaned)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    tokens = [SLANG.get(tok, tok) for tok in cleaned.split()]
    tokens = " ".join(tokens).split()
    if remove_stop:
        tokens = [tok for tok in tokens if tok not in STOPWORDS]
    return " ".join(tokens)


def predict_batch(texts, model, vectorizer, remove_stop):
    cleaned = [clean_text(t, remove_stop) for t in texts]
    preds = model.predict(vectorizer.transform(cleaned))
    return [LABEL_ID.get(p, p) for p in preds], cleaned


def word_scores(model):
    """Skor per kata untuk kelas 'Positive' (nilai negatif = condong ke 'Negative').
    Mendukung Linear SVM (coef_) dan Naive Bayes (feature_log_prob_)."""
    if hasattr(model, "coef_"):
        return model.coef_[0]
    if hasattr(model, "feature_log_prob_"):
        return model.feature_log_prob_[1] - model.feature_log_prob_[0]
    return None


def top_words(cleaned_texts, n=10):
    counter = Counter()
    for t in cleaned_texts:
        for w in set(t.split()):  # hitung per ulasan, bukan per kemunculan
            if len(w) > 2 and w not in SKIP_WORDS:
                counter[w] += 1
    return counter.most_common(n)


def read_uploaded_csv(uploaded):
    raw = uploaded.getvalue()
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.StringIO(text), sep=None, engine="python",
                       on_bad_lines="skip")


def show_summary(df_result):
    total = len(df_result)
    counts = df_result["Sentimen"].value_counts().reindex(ORDER, fill_value=0)

    st.subheader("Ringkasan Sentimen")
    cols = st.columns(3)
    cols[0].metric("Total ulasan", f"{total:,}".replace(",", "."))
    for col, lab in zip(cols[1:], ORDER):
        pct = counts[lab] / total * 100 if total else 0
        col.metric(lab, f"{counts[lab]:,}".replace(",", "."), f"{pct:.1f}%",
                   delta_color="off")
    st.bar_chart(counts.rename("Jumlah ulasan"))

    neg = df_result[df_result["Sentimen"] == "Negatif"]
    st.subheader("Kata yang paling sering muncul di ulasan Negatif")
    if len(neg) == 0:
        st.info("Tidak ada ulasan yang diprediksi Negatif.")
    else:
        tw = top_words(neg["_clean"].tolist(), 10)
        st.dataframe(pd.DataFrame(tw, columns=["Kata", "Muncul di (jumlah ulasan)"]),
                     hide_index=True)
        st.caption("Dihitung dari ulasan yang diprediksi Negatif. Kata umum "
                   "(stopword) disaring. Berguna untuk melihat keluhan utama.")

    st.subheader("Detail hasil per ulasan")
    pilih = st.selectbox("Filter sentimen", ["Semua"] + ORDER)
    view = df_result if pilih == "Semua" else df_result[df_result["Sentimen"] == pilih]
    show_cols = [c for c in view.columns if c != "_clean"]
    st.dataframe(view[show_cols], hide_index=True)

    out = df_result[[c for c in df_result.columns if c != "_clean"]]
    st.download_button("Download hasil (CSV)",
                       out.to_csv(index=False).encode("utf-8-sig"),
                       file_name="hasil_analisis_sentimen.csv", mime="text/csv")


# ---------- load model hasil eksperimen ----------
@st.cache_resource
def load_model():
    return joblib.load("model_sentimen.joblib")


if not os.path.exists("model_sentimen.joblib"):
    st.error("File model_sentimen.joblib belum ada. Jalankan skrip eksperimen dulu "
             "(python eksperimen.py).")
    st.stop()

data = load_model()
model, vectorizer, remove_stop = data["model"], data["vectorizer"], data["remove_stop"]

tab1, tab2, tab3 = st.tabs(["Uji Coba Sentimen", "Analisis Massal", "Hasil Eksperimen"])

# ---------- TAB 1: satu ulasan ----------
with tab1:
    st.subheader("Uji Coba Analisis Sentimen Ulasan")
    user_input = st.text_area("Masukkan teks ulasan produk:",
                              placeholder="contoh: barang bagus, pengiriman cepat")
    if st.button("Analisis Sentimen"):
        if user_input.strip():
            vec = vectorizer.transform([clean_text(user_input, remove_stop)])
            pred = model.predict(vec)[0]

            st.markdown("---")
            st.subheader("Hasil Prediksi")
            if pred == "Positive":
                st.success("Sentimen: Positif")
            else:
                st.error("Sentimen: Negatif")

            scores = word_scores(model)
            if scores is not None:
                terms = vectorizer.get_feature_names_out()
                sign = 1 if pred == "Positive" else -1   # arahkan skor ke kelas hasil prediksi
                nz = vec.nonzero()[1]
                found = sorted(((terms[i], sign * scores[i]) for i in nz),
                               key=lambda x: -x[1])[:5]
                found = [w for w, s in found if s > 0]
                if found:
                    st.write("Kata yang paling mendukung hasil ini:", ", ".join(found))
        else:
            st.warning("Silakan masukkan teks ulasan terlebih dahulu.")

# ---------- TAB 2: analisis massal ----------
with tab2:
    st.subheader("Analisis Banyak Ulasan Sekaligus")
    st.write("Masukkan banyak ulasan, lalu sistem menghitung proporsi sentimen dan "
             "keluhan utamanya. Cocok untuk melihat gambaran seluruh ulasan satu produk.")

    mode = st.radio("Cara memasukkan data", ["Upload file CSV", "Tempel teks (1 ulasan per baris)"],
                    horizontal=True)

    texts, extra = None, None

    if mode == "Upload file CSV":
        up = st.file_uploader("Pilih file CSV", type=["csv"])
        if up is not None:
            try:
                df_in = read_uploaded_csv(up)
            except Exception as e:
                st.error(f"File tidak bisa dibaca: {e}")
                df_in = None
            if df_in is not None:
                if df_in.empty or len(df_in.columns) == 0:
                    st.error("File kosong atau formatnya tidak dikenali.")
                else:
                    cols_list = list(df_in.columns)
                    default = next((i for i, c in enumerate(cols_list)
                                    if str(c).lower() in ("review", "ulasan", "text", "komentar")), 0)
                    col = st.selectbox("Kolom yang berisi teks ulasan", cols_list, index=default)
                    df_in = df_in.dropna(subset=[col])
                    df_in[col] = df_in[col].astype(str)
                    df_in = df_in[df_in[col].str.strip() != ""]
                    if len(df_in) > 50000:
                        st.warning("Data dibatasi 50.000 ulasan pertama.")
                        df_in = df_in.head(50000)
                    st.caption(f"{len(df_in)} ulasan siap dianalisis.")
                    if st.button("Analisis Semua Ulasan", key="btn_csv") and len(df_in) > 0:
                        texts = df_in[col].tolist()
                        extra = df_in.reset_index(drop=True)
    else:
        raw = st.text_area("Tempel ulasan di sini, satu ulasan per baris:", height=200)
        if st.button("Analisis Semua Ulasan", key="btn_txt"):
            lines = [l.strip() for l in raw.splitlines() if l.strip()]
            if lines:
                texts = lines
                extra = pd.DataFrame({"Ulasan": lines})
            else:
                st.warning("Belum ada ulasan yang ditempel.")

    if texts:
        with st.spinner("Menganalisis ulasan..."):
            preds, cleaned = predict_batch(texts, model, vectorizer, remove_stop)
            result = extra.copy()
            result.insert(0, "Sentimen", preds)
            result["_clean"] = cleaned
            st.session_state["hasil_massal"] = result

    if "hasil_massal" in st.session_state:
        st.markdown("---")
        show_summary(st.session_state["hasil_massal"])

# ---------- TAB 3: hasil eksperimen ----------
with tab3:
    st.subheader("Perbandingan Model (Linear SVM vs Naive Bayes)")
    if os.path.exists("hasil_eksperimen.csv"):
        st.dataframe(pd.read_csv("hasil_eksperimen.csv"))
        st.caption("Metrik utama: F1(macro), karena data tidak seimbang "
                   "(sebagian besar ulasan Positif).")
    else:
        st.info("hasil_eksperimen.csv belum ada.")

    st.subheader("Confusion Matrix Model Terbaik")
    if os.path.exists("confusion_matrix_terbaik.png"):
        st.image("confusion_matrix_terbaik.png")
    else:
        st.info("confusion_matrix_terbaik.png belum ada.")
