"""
Aplikasi Klasifikasi Naive Bayes (Streamlit)
Nama : Ruhul Hurum | NRP : 5003241131 | Data Mining & Visualisasi A

Fitur:
  - Data: contoh bawaan (Iris, Wine, Breast Cancer, Play Tennis) atau upload CSV sendiri
  - Model: Gaussian, Multinomial, Complement, Bernoulli, dan Categorical Naive Bayes
  - Evaluasi: accuracy, precision/recall/F1, confusion matrix, ROC-AUC, cross-validation
  - Prediksi: satu data lewat form, atau banyak data lewat upload CSV

Jalankan : streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, OneHotEncoder, OrdinalEncoder

JENIS_MODEL = {
    "Gaussian NB": "Fitur numerik berdistribusi mendekati normal.",
    "Multinomial NB": "Fitur berupa hitungan/frekuensi non-negatif (numerik diskalakan 0-1).",
    "Complement NB": "Varian Multinomial yang lebih stabil untuk kelas tidak seimbang.",
    "Bernoulli NB": "Fitur biner (numerik diskalakan 0-1 lalu dibinerkan dengan ambang).",
    "Categorical NB": "Fitur kategorikal (numerik dibagi menjadi bin kuantil).",
}


# =====================================================================
# DATA
# =====================================================================
def play_tennis():
    return pd.DataFrame({
        "Outlook": ["Sunny", "Sunny", "Overcast", "Rain", "Rain", "Rain", "Overcast",
                    "Sunny", "Sunny", "Rain", "Sunny", "Overcast", "Overcast", "Rain"],
        "Temperature": ["Hot", "Hot", "Hot", "Mild", "Cool", "Cool", "Cool",
                        "Mild", "Cool", "Mild", "Mild", "Mild", "Hot", "Mild"],
        "Humidity": ["High", "High", "High", "High", "Normal", "Normal", "Normal",
                     "High", "Normal", "Normal", "Normal", "High", "Normal", "High"],
        "Wind": ["Weak", "Strong", "Weak", "Weak", "Weak", "Strong", "Strong",
                 "Weak", "Weak", "Weak", "Strong", "Strong", "Weak", "Strong"],
        "PlayTennis": ["No", "No", "Yes", "Yes", "Yes", "No", "Yes",
                       "No", "Yes", "Yes", "Yes", "Yes", "Yes", "No"]})


def muat_contoh(nama):
    if nama == "Play Tennis":
        return play_tennis(), "PlayTennis"
    loader = {"Iris": datasets.load_iris, "Wine": datasets.load_wine,
              "Breast Cancer": datasets.load_breast_cancer}[nama]
    d = loader(as_frame=True)
    df = d.frame.copy()
    df["target"] = df["target"].map(dict(enumerate(d.target_names)))
    return df, "target"


@st.cache_data(show_spinner=False)
def baca_csv(isi, nama):
    import io
    for sep in (",", ";", "\t"):
        df = pd.read_csv(io.BytesIO(isi), sep=sep)
        if df.shape[1] > 1:
            return df
    return df


# =====================================================================
# PEMODELAN
# =====================================================================
def siapkan_X(df, fitur, num_cols, cat_cols):
    X = df[fitur].copy()
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in cat_cols:
        X[c] = X[c].astype("object").where(X[c].notna(), np.nan)
        X[c] = X[c].map(lambda v: v if pd.isna(v) else str(v))
    return X


def deteksi_tipe(df, fitur):
    num = [c for c in fitur if pd.api.types.is_numeric_dtype(df[c])]
    return num, [c for c in fitur if c not in num]


def buat_model(jenis, num_cols, cat_cols, X_all, alpha=1.0, var_smoothing=1e-9,
               n_bins=5, binarize=0.5, fit_prior=True):
    imp_num = SimpleImputer(strategy="median")
    imp_cat = SimpleImputer(strategy="most_frequent")
    min_cat = None

    if jenis == "Categorical NB":
        num = Pipeline([("imp", imp_num),
                        ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile"))])
        kategori = [sorted(X_all[c].dropna().unique()) for c in cat_cols]
        cat = Pipeline([("imp", imp_cat), ("ord", OrdinalEncoder(categories=kategori))])
        min_cat = [n_bins] * len(num_cols) + [len(k) for k in kategori]
        clf = CategoricalNB(alpha=alpha, fit_prior=fit_prior, min_categories=min_cat)
    else:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        cat = Pipeline([("imp", imp_cat), ("oh", onehot)])
        if jenis == "Gaussian NB":
            num = Pipeline([("imp", imp_num)])
            clf = GaussianNB(var_smoothing=var_smoothing)
        else:
            num = Pipeline([("imp", imp_num), ("mm", MinMaxScaler(clip=True))])
            clf = {"Multinomial NB": MultinomialNB(alpha=alpha, fit_prior=fit_prior),
                   "Complement NB": ComplementNB(alpha=alpha, fit_prior=fit_prior),
                   "Bernoulli NB": BernoulliNB(alpha=alpha, binarize=binarize, fit_prior=fit_prior)}[jenis]

    langkah = []
    if num_cols:
        langkah.append(("num", num, num_cols))
    if cat_cols:
        langkah.append(("cat", cat, cat_cols))
    prep = ColumnTransformer(langkah)
    return Pipeline([("prep", prep), ("nb", clf)])


def latih_evaluasi(df, target, fitur, jenis, params, test_size, seed, k_cv):
    num_cols, cat_cols = deteksi_tipe(df, fitur)
    data = df.dropna(subset=[target])
    X = siapkan_X(data, fitur, num_cols, cat_cols)
    y = data[target].astype(str)
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    except ValueError:                       # kelas terlalu sedikit untuk stratifikasi
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed)

    model = buat_model(jenis, num_cols, cat_cols, X, **params)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)
    kelas = list(model.classes_)

    p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
    hasil = dict(model=model, kelas=kelas, num_cols=num_cols, cat_cols=cat_cols, X_all=X,
                 n_latih=len(X_tr), n_uji=len(X_te),
                 acc_latih=accuracy_score(y_tr, model.predict(X_tr)),
                 acc=accuracy_score(y_te, pred), prec=p, rec=r, f1=f,
                 cm=confusion_matrix(y_te, pred, labels=kelas),
                 laporan=pd.DataFrame(classification_report(y_te, pred, output_dict=True, zero_division=0)).T,
                 tabel_uji=X_te.assign(Aktual=y_te.values, Prediksi=pred,
                                       Probabilitas=proba.max(axis=1).round(4)))
    try:
        hasil["auc"] = (roc_auc_score(y_te, proba[:, 1]) if len(kelas) == 2 else
                        roc_auc_score(y_te, proba, multi_class="ovr", labels=kelas))
    except ValueError:
        hasil["auc"] = None
    if k_cv and k_cv >= 2 and y.value_counts().min() >= k_cv:
        cv = StratifiedKFold(n_splits=k_cv, shuffle=True, random_state=seed)
        hasil["cv"] = cross_val_score(buat_model(jenis, num_cols, cat_cols, X, **params), X, y, cv=cv)
    else:
        hasil["cv"] = None
    return hasil


def parameter_model(hasil):
    """Prior kelas dan (untuk Gaussian NB) rata-rata & varians fitur per kelas."""
    nb = hasil["model"].named_steps["nb"]
    nama = hasil["model"].named_steps["prep"].get_feature_names_out()
    nama = [n.split("__", 1)[-1] for n in nama]
    nilai_prior = nb.class_prior_ if isinstance(nb, GaussianNB) else np.exp(nb.class_log_prior_)
    prior = pd.Series(nilai_prior, index=hasil["kelas"], name="prior")
    ekstra = {}
    if isinstance(nb, GaussianNB):
        ekstra["Rata-rata (theta) per kelas"] = pd.DataFrame(nb.theta_, index=hasil["kelas"], columns=nama)
        ekstra["Varians (sigma) per kelas"] = pd.DataFrame(nb.var_, index=hasil["kelas"], columns=nama)
    return prior, ekstra


def plot_cm(cm, kelas, normal):
    M = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normal else cm
    fig, ax = plt.subplots(figsize=(max(4, 0.9 * len(kelas) + 2), max(3.5, 0.8 * len(kelas) + 1.5)))
    im = ax.imshow(M, cmap="Blues")
    ax.set_xticks(range(len(kelas)), kelas, rotation=30, ha="right")
    ax.set_yticks(range(len(kelas)), kelas)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title("Confusion Matrix")
    for i in range(len(kelas)):
        for j in range(len(kelas)):
            ax.text(j, i, f"{M[i, j]:.2f}" if normal else int(M[i, j]), ha="center", va="center",
                    color="white" if M[i, j] > M.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


# =====================================================================
# APLIKASI
# =====================================================================
def main():
    st.set_page_config(page_title="Naive Bayes", layout="wide")
    st.title("Aplikasi Klasifikasi Naive Bayes")
    st.caption("Ruhul Hurum | 5003241131 | Data Mining & Visualisasi A")

    # ---------------- sidebar: data ----------------
    with st.sidebar:
        st.header("1. Data")
        sumber = st.radio("Sumber data", ["Contoh bawaan", "Upload CSV"])
        if sumber == "Contoh bawaan":
            nama = st.selectbox("Dataset", ["Iris", "Wine", "Breast Cancer", "Play Tennis"])
            df, target_default = muat_contoh(nama)
            sig_data = nama
        else:
            up = st.file_uploader("File CSV", type="csv")
            if up is None:
                st.info("Upload file CSV untuk mulai.")
                st.stop()
            df = baca_csv(up.getvalue(), up.name)
            target_default = df.columns[-1]
            sig_data = up.name

        target = st.selectbox("Kolom target (kelas)", df.columns,
                              index=list(df.columns).index(target_default))
        kandidat = [c for c in df.columns if c != target]
        fitur = st.multiselect("Fitur", kandidat, default=kandidat)

    if not fitur:
        st.warning("Pilih minimal satu fitur."); st.stop()
    n_kelas = df[target].nunique()
    if n_kelas > 20 or n_kelas < 2:
        st.error(f"Kolom target '{target}' punya {n_kelas} nilai unik. "
                 "Pilih kolom kategorikal dengan 2 sampai 20 kelas.")
        st.stop()
    num_cols, cat_cols = deteksi_tipe(df, fitur)

    # ---------------- sidebar: model ----------------
    with st.sidebar:
        st.header("2. Model")
        jenis = st.selectbox("Jenis Naive Bayes", list(JENIS_MODEL))
        st.caption(JENIS_MODEL[jenis])
        params = {}
        if jenis == "Gaussian NB":
            params["var_smoothing"] = 10 ** st.slider("log10(var_smoothing)", -12.0, -1.0, -9.0, 0.5)
        else:
            params["alpha"] = st.slider("Laplace smoothing (alpha)", 0.0, 5.0, 1.0, 0.1)
            params["fit_prior"] = st.checkbox("Pelajari prior kelas dari data", True)
        if jenis == "Categorical NB":
            params["n_bins"] = st.slider("Jumlah bin untuk fitur numerik", 2, 10, 5)
        if jenis == "Bernoulli NB":
            params["binarize"] = st.slider("Ambang binarisasi (skala 0-1)", 0.0, 1.0, 0.5, 0.05)
        st.header("3. Pengujian")
        test_size = st.slider("Porsi data uji", 0.1, 0.5, 0.2, 0.05)
        seed = st.number_input("Random seed", 0, 9999, 42)
        k_cv = st.slider("Fold cross-validation (0 = nonaktif)", 0, 10, 5)

    sig = (sig_data, target, tuple(fitur), jenis, tuple(sorted(params.items())), test_size, seed, k_cv)
    t1, t2, t3 = st.tabs(["Data", "Pelatihan & Evaluasi", "Prediksi"])

    # ---------------- tab data ----------------
    with t1:
        c = st.columns(4)
        c[0].metric("Baris", f"{len(df):,}"); c[1].metric("Fitur dipilih", len(fitur))
        c[2].metric("Numerik / Kategorikal", f"{len(num_cols)} / {len(cat_cols)}")
        c[3].metric("Jumlah kelas", n_kelas)
        st.dataframe(df.head(100))
        a, b = st.columns(2)
        a.write("**Tipe & missing value**")
        a.dataframe(pd.DataFrame({"tipe": df[fitur + [target]].dtypes.astype(str),
                                  "missing": df[fitur + [target]].isna().sum()}))
        b.write("**Distribusi kelas**")
        dist = df[target].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3))
        dist.plot.bar(ax=ax, color="#3b7dd8"); ax.set_ylabel("Jumlah")
        fig.tight_layout(); b.pyplot(fig); plt.close(fig)
        if jenis != "Categorical NB" and cat_cols:
            st.info("Fitur kategorikal otomatis di-one-hot encoding. Untuk data kategorikal murni, "
                    "Categorical NB biasanya lebih tepat.")

    # ---------------- tab evaluasi ----------------
    with t2:
        if st.button("Latih model", type="primary"):
            try:
                with st.spinner("Melatih ..."):
                    st.session_state["hasil"] = (sig, latih_evaluasi(df, target, fitur, jenis, params,
                                                                      test_size, int(seed), k_cv))
            except Exception as e:
                st.error(f"Gagal melatih model: {e}")
        simpanan = st.session_state.get("hasil")
        if simpanan is None or simpanan[0] != sig:
            st.info("Atur pengaturan di sidebar, lalu klik **Latih model**.")
        else:
            h = simpanan[1]
            c = st.columns(5)
            c[0].metric("Akurasi uji", f"{h['acc']:.4f}")
            c[1].metric("Precision (macro)", f"{h['prec']:.4f}")
            c[2].metric("Recall (macro)", f"{h['rec']:.4f}")
            c[3].metric("F1 (macro)", f"{h['f1']:.4f}")
            c[4].metric("ROC-AUC", f"{h['auc']:.4f}" if h['auc'] is not None else "-")
            st.write(f"Data latih: **{h['n_latih']:,}** | data uji: **{h['n_uji']:,}** | "
                     f"akurasi latih: **{h['acc_latih']:.4f}**")
            if h["cv"] is not None:
                st.write(f"Cross-validation: rata-rata **{h['cv'].mean():.4f}** "
                         f"(std {h['cv'].std():.4f}) dari {len(h['cv'])} fold")

            a, b = st.columns(2)
            with a:
                normal = st.checkbox("Normalisasi per baris", False)
                fig = plot_cm(h["cm"], h["kelas"], normal)
                st.pyplot(fig); plt.close(fig)
            with b:
                st.write("**Laporan klasifikasi**")
                st.dataframe(h["laporan"].round(4))

            prior, ekstra = parameter_model(h)
            st.write("**Prior kelas**"); st.dataframe(prior.to_frame().T.round(4))
            for judul, tabel_ in ekstra.items():
                st.write(f"**{judul}**"); st.dataframe(tabel_.round(4))

            st.write("**Hasil pada data uji**")
            st.dataframe(h["tabel_uji"])
            st.download_button("Unduh hasil data uji (CSV)", h["tabel_uji"].to_csv(index=False).encode(),
                               "hasil_data_uji.csv", "text/csv")

    # ---------------- tab prediksi ----------------
    with t3:
        simpanan = st.session_state.get("hasil")
        if simpanan is None or simpanan[0] != sig:
            st.info("Latih model dulu di tab **Pelatihan & Evaluasi**.")
        else:
            h = simpanan[1]; model = h["model"]; X_all = h["X_all"]
            st.write("**Prediksi satu data**")
            nilai = {}
            kolom = st.columns(3)
            for i, c in enumerate(fitur):
                with kolom[i % 3]:
                    if c in h["num_cols"]:
                        s = X_all[c]
                        nilai[c] = st.number_input(c, value=float(s.median()),
                                                   min_value=float(s.min()), max_value=float(s.max()),
                                                   format="%.4f")
                    else:
                        nilai[c] = st.selectbox(c, sorted(X_all[c].dropna().unique()))
            proba = model.predict_proba(pd.DataFrame([nilai])[fitur])[0]
            hasil_pred = pd.Series(proba, index=h["kelas"], name="probabilitas").sort_values(ascending=False)
            st.success(f"Prediksi kelas: **{hasil_pred.index[0]}** (probabilitas {hasil_pred.iloc[0]:.2%})")
            fig, ax = plt.subplots(figsize=(6, 2.5 + 0.2 * len(proba)))
            hasil_pred[::-1].plot.barh(ax=ax, color="#3b7dd8"); ax.set_xlim(0, 1)
            ax.set_xlabel("Probabilitas posterior"); fig.tight_layout()
            st.pyplot(fig); plt.close(fig)

            st.divider()
            st.write("**Prediksi banyak data (upload CSV)**")
            st.caption("CSV harus memuat kolom fitur: " + ", ".join(fitur))
            up2 = st.file_uploader("CSV data baru", type="csv", key="batch")
            if up2 is not None:
                baru = baca_csv(up2.getvalue(), up2.name)
                hilang = [c for c in fitur if c not in baru.columns]
                if hilang:
                    st.error("Kolom tidak ditemukan: " + ", ".join(hilang))
                else:
                    Xb = siapkan_X(baru, fitur, h["num_cols"], h["cat_cols"])
                    pb = model.predict_proba(Xb)
                    out = baru.copy()
                    out["Prediksi"] = model.predict(Xb)
                    out["Probabilitas"] = pb.max(axis=1).round(4)
                    st.dataframe(out)
                    st.download_button("Unduh hasil prediksi (CSV)", out.to_csv(index=False).encode(),
                                       "hasil_prediksi.csv", "text/csv")


if __name__ == "__main__":
    main()
