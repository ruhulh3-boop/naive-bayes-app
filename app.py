import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB, MultinomialNB
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder, MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Dashboard Klasifikasi Naive Bayes",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8f9fa;
        border-left: 5px solid #2b5876;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 10px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# DATA DEFAULT
# ==============================================================================
def get_default_data() -> pd.DataFrame:
    data = {
        "No": range(1, 15),
        "Cuaca": [
            "Cerah", "Cerah", "Mendung", "Hujan", "Hujan", "Hujan", "Mendung",
            "Cerah", "Cerah", "Hujan", "Cerah", "Mendung", "Mendung", "Hujan",
        ],
        "Jarak_Kos": [
            "Dekat", "Dekat", "Dekat", "Sedang", "Jauh", "Jauh", "Jauh",
            "Sedang", "Dekat", "Sedang", "Sedang", "Sedang", "Dekat", "Sedang",
        ],
        "Jam_Bangun": [
            "Pagi", "Siang", "Pagi", "Pagi", "Pagi", "Siang", "Pagi",
            "Siang", "Pagi", "Pagi", "Siang", "Pagi", "Pagi", "Siang",
        ],
        "Transportasi": [
            "Jalan_Kaki", "Motor", "Motor", "Angkutan_Umum", "Motor", "Motor", "Angkutan_Umum",
            "Motor", "Jalan_Kaki", "Jalan_Kaki", "Motor", "Angkutan_Umum", "Motor", "Angkutan_Umum",
        ],
        "Status": [
            "Tepat_Waktu", "Tepat_Waktu", "Tepat_Waktu", "Tepat_Waktu", "Terlambat", "Terlambat", "Tepat_Waktu",
            "Terlambat", "Tepat_Waktu", "Tepat_Waktu", "Tepat_Waktu", "Tepat_Waktu", "Tepat_Waktu", "Terlambat",
        ],
    }
    return pd.DataFrame(data)


# ==============================================================================
# KELAS HYBRID / MIXED NAIVE BAYES (KATEGORIK + KONTINU)
# ==============================================================================
class MixedNaiveBayesClassifier:
    """
    Implementasi Naive Bayes fleksibel yang mendukung:
    1. Auto / Mixed: Menggabungkan log-probabilitas CategoricalNB (fitur kategorik)
       dan GaussianNB (fitur numerik kontinu).
    2. Categorical: Khusus data kategorik (OrdinalEncoder + Laplace Smoothing).
    3. Gaussian: Khusus data numerik kontinu (distribusi Normal).
    4. Multinomial: Khusus data frekuensi/diskrit non-negatif.
    """

    def __init__(self, mode="Auto (Mixed: Kategorik + Kontinu)", alpha=1.0, var_smoothing=1e-9):
        self.mode = mode
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.cat_cols = []
        self.num_cols = []
        self.label_encoder = LabelEncoder()
        self.ordinal_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=int,
        )
        self.cat_nb = None
        self.num_nb = None
        self.scaler = MinMaxScaler()
        self.classes_ = None
        self.class_priors_ = None

    def fit(self, X: pd.DataFrame, y: pd.Series, cat_cols: list, num_cols: list):
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        y_enc = self.label_encoder.fit_transform(y.astype(str))
        self.classes_ = self.label_encoder.classes_

        counts = np.bincount(y_enc)
        self.class_priors_ = counts / len(y_enc)

        if self.mode == "Auto (Mixed: Kategorik + Kontinu)":
            if len(self.cat_cols) > 0:
                X_cat = self.ordinal_encoder.fit_transform(X[self.cat_cols].astype(str)).astype(int)
                min_cats = [max(2, int(X_cat[:, i].max()) + 1) for i in range(X_cat.shape[1])]
                self.cat_nb = CategoricalNB(alpha=self.alpha, min_categories=min_cats)
                self.cat_nb.fit(X_cat, y_enc)

            if len(self.num_cols) > 0:
                X_num = X[self.num_cols].astype(float).values
                self.num_nb = GaussianNB(var_smoothing=self.var_smoothing)
                self.num_nb.fit(X_num, y_enc)

        elif self.mode == "Categorical NB (Data Kategorik)":
            all_cols = self.cat_cols + self.num_cols
            X_cat = self.ordinal_encoder.fit_transform(X[all_cols].astype(str)).astype(int)
            min_cats = [max(2, int(X_cat[:, i].max()) + 1) for i in range(X_cat.shape[1])]
            self.cat_nb = CategoricalNB(alpha=self.alpha, min_categories=min_cats)
            self.cat_nb.fit(X_cat, y_enc)

        elif self.mode == "Gaussian NB (Data Kontinu)":
            X_proc = X.copy()
            if len(self.cat_cols) > 0:
                X_proc[self.cat_cols] = self.ordinal_encoder.fit_transform(X_proc[self.cat_cols].astype(str)).astype(int)
            self.num_nb = GaussianNB(var_smoothing=self.var_smoothing)
            self.num_nb.fit(X_proc.astype(float).values, y_enc)

        elif self.mode == "Multinomial NB (Data Frekuensi/Diskrit)":
            X_proc = X.copy()
            if len(self.cat_cols) > 0:
                X_proc[self.cat_cols] = self.ordinal_encoder.fit_transform(X_proc[self.cat_cols].astype(str)).astype(int)
            X_scaled = self.scaler.fit_transform(X_proc.astype(float).values)
            self.num_nb = MultinomialNB(alpha=self.alpha)
            self.num_nb.fit(X_scaled, y_enc)

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        n_samples = len(X)
        n_classes = len(self.classes_)
        log_prior = np.log(np.clip(self.class_priors_, 1e-12, 1.0))

        if self.mode == "Auto (Mixed: Kategorik + Kontinu)":
            joint_log_likelihood = np.tile(log_prior, (n_samples, 1))

            if self.cat_nb is not None and len(self.cat_cols) > 0:
                X_cat = self.ordinal_encoder.transform(X[self.cat_cols].astype(str)).astype(int)
                for col_idx in range(X_cat.shape[1]):
                    max_valid = self.cat_nb.category_count_[col_idx].shape[1] - 1
                    invalid_mask = (X_cat[:, col_idx] < 0) | (X_cat[:, col_idx] > max_valid)
                    X_cat[invalid_mask, col_idx] = 0
                cat_jll = self.cat_nb._joint_log_likelihood(X_cat) - self.cat_nb.class_log_prior_
                joint_log_likelihood += cat_jll

            if self.num_nb is not None and len(self.num_cols) > 0:
                X_num = X[self.num_cols].astype(float).values
                num_jll = self.num_nb._joint_log_likelihood(X_num) - np.log(self.num_nb.class_prior_)
                joint_log_likelihood += num_jll

            log_prob_x = np.logaddexp.reduce(joint_log_likelihood, axis=1, keepdims=True)
            probs = np.exp(joint_log_likelihood - log_prob_x)
            return probs

        elif self.mode == "Categorical NB (Data Kategorik)":
            all_cols = self.cat_cols + self.num_cols
            X_cat = self.ordinal_encoder.transform(X[all_cols].astype(str)).astype(int)
            for col_idx in range(X_cat.shape[1]):
                max_valid = self.cat_nb.category_count_[col_idx].shape[1] - 1
                invalid_mask = (X_cat[:, col_idx] < 0) | (X_cat[:, col_idx] > max_valid)
                X_cat[invalid_mask, col_idx] = 0
            return self.cat_nb.predict_proba(X_cat)

        elif self.mode == "Gaussian NB (Data Kontinu)":
            X_proc = X.copy()
            if len(self.cat_cols) > 0:
                X_proc[self.cat_cols] = self.ordinal_encoder.transform(X_proc[self.cat_cols].astype(str)).astype(int)
            return self.num_nb.predict_proba(X_proc.astype(float).values)

        elif self.mode == "Multinomial NB (Data Frekuensi/Diskrit)":
            X_proc = X.copy()
            if len(self.cat_cols) > 0:
                X_proc[self.cat_cols] = self.ordinal_encoder.transform(X_proc[self.cat_cols].astype(str)).astype(int)
            X_scaled = np.clip(self.scaler.transform(X_proc.astype(float).values), 0, None)
            return self.num_nb.predict_proba(X_scaled)

        return np.ones((n_samples, n_classes)) / n_classes

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.label_encoder.inverse_transform(idx)


# ==============================================================================
# INISIALISASI SESSION STATE
# ==============================================================================
if "df_active" not in st.session_state:
    st.session_state["df_active"] = get_default_data()
if "data_source_name" not in st.session_state:
    st.session_state["data_source_name"] = "Dataset Default (Ketepatan Waktu Kuliah - 14 Baris)"


# ==============================================================================
# SIDEBAR: KONFIGURASI DATA, SPLIT & MODEL NAIVE BAYES
# ==============================================================================
with st.sidebar:
    st.title("⚙️ Pengaturan Sistem")

    # 1. Sumber Data
    st.subheader("1. Sumber Data")
    source_option = st.radio(
        "Pilih Sumber Dataset:",
        ["Gunakan Data Awal (Default)", "Upload File CSV"],
        index=0,
    )

    if source_option == "Upload File CSV":
        uploaded_file = st.file_uploader("Unggah file CSV (.csv)", type=["csv"])
        sep_choice = st.selectbox("Pemisah Kolom (Delimiter):", [",", ";", "Tab"], index=0)
        actual_sep = "\t" if sep_choice == "Tab" else sep_choice

        if uploaded_file is not None:
            try:
                df_uploaded = pd.read_csv(uploaded_file, sep=actual_sep)
                if st.button("Terapkan Dataset CSV", type="primary", width="stretch"):
                    st.session_state["df_active"] = df_uploaded
                    st.session_state["data_source_name"] = f"File CSV: {uploaded_file.name}"
                    st.success("Dataset CSV berhasil dimuat!")
            except Exception as e:
                st.error(f"Gagal membaca CSV: {e}")

    if st.button("🔄 Reset ke Data Awal (14 Baris)", width="stretch"):
        st.session_state["df_active"] = get_default_data()
        st.session_state["data_source_name"] = "Dataset Default (Ketepatan Waktu Kuliah - 14 Baris)"
        st.rerun()

    st.divider()

    # 2. Konfigurasi Variabel
    df_current = st.session_state["df_active"]
    all_columns = list(df_current.columns)

    st.subheader("2. Pemilihan Variabel")
    default_target_idx = len(all_columns) - 1
    target_col = st.selectbox(
        "Variabel Target (Y / Kelas):",
        options=all_columns,
        index=default_target_idx,
    )

    candidate_features = [c for c in all_columns if c != target_col]
    default_features = [c for c in candidate_features if c.lower() not in ["no", "id", "index", "nomor"]]
    if not default_features:
        default_features = candidate_features

    feature_cols = st.multiselect(
        "Variabel Prediktor (X / Fitur):",
        options=candidate_features,
        default=default_features,
    )

    st.divider()

    # 3. Pengaturan Varian Naive Bayes
    st.subheader("3. Metode Naive Bayes")
    nb_mode = st.selectbox(
        "Varian Algoritma Naive Bayes:",
        [
            "Auto (Mixed: Kategorik + Kontinu)",
            "Categorical NB (Data Kategorik)",
            "Gaussian NB (Data Kontinu)",
            "Multinomial NB (Data Frekuensi/Diskrit)",
        ],
        help="Mode 'Auto (Mixed)' otomatis mendeteksi kolom kategorik (CategoricalNB) dan kolom numerik kontinu (GaussianNB) secara bersamaan.",
    )

    alpha_val = st.slider(
        "Laplace Smoothing (Alpha):",
        min_value=0.0,
        max_value=5.0,
        value=1.0,
        step=0.1,
        help="Mencegah probabilitas nol (zero-frequency problem) pada fitur kategorik.",
    )

    var_smooth_exp = st.slider(
        "Gaussian Var Smoothing (10^-x):",
        min_value=1,
        max_value=12,
        value=9,
        help="Stabilitas varians untuk perhitungan distribusi Normal pada fitur kontinu.",
    )
    var_smoothing = 10 ** (-var_smooth_exp)

    st.divider()

    # 4. Pengaturan Pembagian Data (Train-Test Split)
    st.subheader("4. Skenario Evaluasi / Split Data")
    eval_mode = st.radio(
        "Mode Pelatihan & Pengujian:",
        [
            "Train-Test Split (Uji pada Data Testing)",
            "Latih Penuh 100% Data (Full Training)",
        ],
        index=0,
        help="Pilih 'Train-Test Split' untuk memisahkan data latih & uji secara murni agar evaluasi lebih objektif.",
    )

    if eval_mode == "Train-Test Split (Uji pada Data Testing)":
        test_size_pct = st.slider("Persentase Data Testing (%):", 10, 50, 25, step=5)
        test_size = test_size_pct / 100.0
        use_stratify = st.checkbox("Gunakan Stratified Split (Jaga Proporsi Kelas)", value=True)
        random_seed = st.number_input("Random State (Seed):", min_value=0, max_value=9999, value=42, step=1)
    else:
        test_size = 0.0
        use_stratify = False
        random_seed = 42


# ==============================================================================
# VALIDASI KOLOM & DETEKSI TIPE DATA
# ==============================================================================
st.title("📊 Aplikasi Klasifikasi Naive Bayes Interaktif")
st.caption(
    f"Sumber Aktif: **{st.session_state['data_source_name']}** | "
    f"Total Baris: **{len(df_current)}** | Total Kolom: **{len(df_current.columns)}**"
)

if len(feature_cols) == 0:
    st.warning("⚠️ Silakan pilih minimal satu **Variabel Prediktor (X)** di sidebar sebelah kiri.")
    st.stop()

df_clean = df_current[feature_cols + [target_col]].dropna().copy()
dropped_rows = len(df_current) - len(df_clean)
if dropped_rows > 0:
    st.info(f"ℹ️ Terdapat {dropped_rows} baris dengan nilai kosong (NaN) yang otomatis dibersihkan sebelum pemodelan.")

cat_cols = []
num_cols = []
for col in feature_cols:
    if pd.api.types.is_numeric_dtype(df_clean[col]) and df_clean[col].nunique() > 5:
        num_cols.append(col)
    elif pd.api.types.is_float_dtype(df_clean[col]):
        num_cols.append(col)
    else:
        cat_cols.append(col)


# ==============================================================================
# PEMBAGIAN DATA & PELATIHAN MODEL
# ==============================================================================
X_all = df_clean[feature_cols]
y_all = df_clean[target_col].astype(str)

split_warning = None
if eval_mode == "Train-Test Split (Uji pada Data Testing)":
    try:
        stratify_arg = y_all if use_stratify else None
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=test_size, random_state=random_seed, stratify=stratify_arg
        )
    except ValueError as e:
        split_warning = f"Stratified split gagal karena jumlah sampel per kelas terlalu sedikit ({e}). Dialihkan ke random split biasa."
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=test_size, random_state=random_seed, stratify=None
        )
else:
    X_train, y_train = X_all.copy(), y_all.copy()
    X_test, y_test = X_all.copy(), y_all.copy()

model = MixedNaiveBayesClassifier(mode=nb_mode, alpha=alpha_val, var_smoothing=var_smoothing)
model.fit(X_train, y_train, cat_cols=cat_cols, num_cols=num_cols)

y_pred_test = model.predict(X_test)
y_prob_test = model.predict_proba(X_test)


# ==============================================================================
# TABS NAVIGASI UTAMA
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Eksplorasi & Edit Data",
    "2️⃣ Visualisasi Proporsi Data",
    "3️⃣ Evaluasi & Uji Model",
    "4️⃣ Mesin Prediksi Data Baru",
])


# ==============================================================================
# TAB 1: EKSPLORASI & EDIT DATA
# ==============================================================================
with tab1:
    st.subheader("🔍 Eksplorasi & Editor Dataset")
    st.write(
        "Anda dapat mengubah nilai sel secara langsung, menambah baris baru, atau menghapus baris pada tabel interaktif di bawah ini. "
        "Klik **Simpan Perubahan Data** agar model langsung diperbarui."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Observasi", f"{len(df_clean)} baris")
    c2.metric("Fitur Kategorik", f"{len(cat_cols)} kolom")
    c3.metric("Fitur Kontinu (Numerik)", f"{len(num_cols)} kolom")
    c4.metric("Jumlah Kelas Target", f"{y_all.nunique()} kelas")

    edited_df = st.data_editor(
        df_current,
        num_rows="dynamic",
        width="stretch",
        key="interactive_data_editor",
    )

    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        if st.button("💾 Simpan Perubahan Data ke Model", type="primary", width="stretch"):
            st.session_state["df_active"] = edited_df
            st.session_state["data_source_name"] = "Dataset Diedit Manual"
            st.success("Perubahan data berhasil disimpan dan model telah dilatih ulang!")
            st.rerun()

    with col_btn2:
        csv_export = edited_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Unduh Dataset Aktif (.csv)",
            data=csv_export,
            file_name="dataset_naive_bayes.csv",
            mime="text/csv",
            width="stretch",
        )

    st.divider()
    st.subheader("📋 Ringkasan Statistik & Tipe Variabel")

    col_info1, col_info2 = st.columns(2)
    with col_info1:
        st.markdown("**1. Detail Tipe Kolom & Missing Values**")
        info_df = pd.DataFrame({
            "Kolom": df_current.columns,
            "Tipe Data Pandas": df_current.dtypes.astype(str).values,
            "Peran": [
                "Target (Y)" if c == target_col else (
                    "Prediktor Kontinu" if c in num_cols else (
                        "Prediktor Kategorik" if c in cat_cols else "Tidak Dipakai (ID/Lainnya)"
                    )
                )
                for c in df_current.columns
            ],
            "Nilai Unik": [df_current[c].nunique() for c in df_current.columns],
            "Kosong (NaN)": [df_current[c].isna().sum() for c in df_current.columns],
        })
        st.dataframe(info_df, width="stretch", hide_index=True)

    with col_info2:
        st.markdown(f"**2. Distribusi Kelas Target (`{target_col}`)**")
        target_counts = y_all.value_counts().reset_index()
        target_counts.columns = [target_col, "Jumlah"]
        target_counts["Persentase (%)"] = (target_counts["Jumlah"] / len(y_all) * 100).round(2)
        st.dataframe(target_counts, width="stretch", hide_index=True)

    if len(cat_cols) > 0:
        st.markdown("**3. Statistik Deskriptif Fitur Kategorik**")
        st.dataframe(df_clean[cat_cols + [target_col]].astype(str).describe(), width="stretch")

    if len(num_cols) > 0:
        st.markdown("**4. Statistik Deskriptif Fitur Kontinu (Numerik)**")
        st.dataframe(df_clean[num_cols].describe().T, width="stretch")

    st.divider()
    st.subheader("🧮 Tabel Probabilitas Prior & Likelihood (Data Training)")
    st.write("Menampilkan peluang masing-masing nilai fitur terhadap setiap kelas target berdasarkan data latih.")

    prior_df = pd.DataFrame({
        "Kelas Target": model.classes_,
        "Jumlah Sampel Train": [int(sum(y_train == c)) for c in model.classes_],
        "Prior P(Y)": np.round(model.class_priors_, 4),
    })
    st.dataframe(prior_df, width="stretch", hide_index=True)

    if len(cat_cols) > 0:
        selected_cat_detail = st.selectbox("Lihat Tabel Probabilitas Bersyarat P(X | Y) untuk Fitur Kategorik:", cat_cols)
        ct_prob = pd.crosstab(
            X_train[selected_cat_detail],
            y_train,
            normalize="columns",
        ).round(4)
        ct_count = pd.crosstab(X_train[selected_cat_detail], y_train)
        c_lk1, c_lk2 = st.columns(2)
        with c_lk1:
            st.caption(f"Frekuensi Kemunculan (`{selected_cat_detail}` vs `{target_col}`)")
            st.dataframe(ct_count, width="stretch")
        with c_lk2:
            st.caption(f"Probabilitas Bersyarat P({selected_cat_detail} | {target_col})")
            st.dataframe(ct_prob, width="stretch")

    if len(num_cols) > 0:
        st.markdown("**Parameter Distribusi Normal (Mean & Std Dev) Fitur Kontinu per Kelas:**")
        num_stats = df_clean.loc[X_train.index].groupby(target_col)[num_cols].agg(["mean", "std"]).round(4)
        st.dataframe(num_stats, width="stretch")


# ==============================================================================
# TAB 2: VISUALISASI PROPORSI & KEJELASAN DATA
# ==============================================================================
with tab2:
    st.subheader("📈 Visualisasi Proporsi & Pola Data")
    sns.set_theme(style="whitegrid")

    col_v1, col_v2 = st.columns(2)

    with col_v1:
        st.markdown(f"**Proporsi Kelas Target: `{target_col}`**")
        fig1, ax1 = plt.subplots(figsize=(6, 4.2))
        counts = y_all.value_counts()
        colors = sns.color_palette("Set2", len(counts))
        total_samples = sum(counts.values)
        wedges, texts, autotexts = ax1.pie(
            counts.values,
            labels=counts.index,
            autopct=lambda pct: f"{pct:.1f}%\n({int(round(pct / 100.0 * total_samples))})",
            startangle=140,
            colors=colors,
            wedgeprops=dict(width=0.45, edgecolor="white"),
            textprops=dict(fontsize=10, fontweight="bold"),
        )
        ax1.set_title(f"Distribusi Kelas {target_col}", fontsize=12, fontweight="bold")
        st.pyplot(fig1)

    with col_v2:
        st.markdown("**Perbandingan Frekuensi Kelas Target**")
        fig2, ax2 = plt.subplots(figsize=(6, 4.2))
        sns.barplot(x=counts.index, y=counts.values, palette="Set2", ax=ax2, hue=counts.index, legend=False)
        for container in ax2.containers:
            ax2.bar_label(container, fontweight="bold", padding=3)
        ax2.set_ylabel("Jumlah Data")
        ax2.set_xlabel(target_col)
        ax2.set_title(f"Jumlah Sampel per Kelas {target_col}", fontsize=12, fontweight="bold")
        ax2.set_ylim(0, max(counts.values) * 1.18)
        st.pyplot(fig2)

    st.divider()

    if len(cat_cols) > 0:
        st.markdown("### 📊 Proporsi Fitur Kategorik terhadap Kelas Target")
        prop_type = st.radio(
            "Tampilan Grafik Kategorik:",
            ["Jumlah Frekuensi (Count)", "Proporsi Persentase 100% (Stacked)"],
            horizontal=True,
        )

        n_cats = len(cat_cols)
        cols_per_row = 2
        for i in range(0, n_cats, cols_per_row):
            grid_cols = st.columns(cols_per_row)
            for j in range(cols_per_row):
                if i + j < n_cats:
                    feat = cat_cols[i + j]
                    with grid_cols[j]:
                        fig, ax = plt.subplots(figsize=(6, 4))
                        if prop_type == "Jumlah Frekuensi (Count)":
                            sns.countplot(data=df_clean, x=feat, hue=target_col, palette="viridis", ax=ax)
                            for container in ax.containers:
                                ax.bar_label(container, fontsize=9, padding=2)
                            ax.set_ylabel("Frekuensi")
                        else:
                            ct = pd.crosstab(df_clean[feat], df_clean[target_col], normalize="index") * 100
                            ct.plot(kind="bar", stacked=True, colormap="viridis", ax=ax, edgecolor="white")
                            ax.set_ylabel("Persentase (%)")
                            ax.legend(title=target_col, bbox_to_anchor=(1.02, 1), loc="upper left")
                            plt.xticks(rotation=0)

                        ax.set_title(f"{feat} vs {target_col}", fontsize=11, fontweight="bold")
                        ax.set_xlabel(feat)
                        plt.tight_layout()
                        st.pyplot(fig)

    if len(num_cols) > 0:
        st.divider()
        st.markdown("### 📉 Sebaran Fitur Kontinu (Numerik) per Kelas Target")
        selected_num_viz = st.selectbox("Pilih Fitur Kontinu untuk Divisualisasikan:", num_cols)

        c_num1, c_num2 = st.columns(2)
        with c_num1:
            fig_hist, ax_hist = plt.subplots(figsize=(6, 4))
            sns.histplot(
                data=df_clean,
                x=selected_num_viz,
                hue=target_col,
                kde=True,
                element="step",
                palette="Set1",
                ax=ax_hist,
            )
            ax_hist.set_title(f"Distribusi & Kurva Densitas: {selected_num_viz}", fontweight="bold")
            st.pyplot(fig_hist)

        with c_num2:
            fig_box, ax_box = plt.subplots(figsize=(6, 4))
            sns.boxplot(
                data=df_clean,
                x=target_col,
                y=selected_num_viz,
                hue=target_col,
                palette="Set2",
                legend=False,
                ax=ax_box,
            )
            sns.stripplot(data=df_clean, x=target_col, y=selected_num_viz, color="black", alpha=0.6, ax=ax_box)
            ax_box.set_title(f"Boxplot Sebaran: {selected_num_viz} per {target_col}", fontweight="bold")
            st.pyplot(fig_box)


# ==============================================================================
# TAB 3: EVALUASI MODEL (TRAIN-TEST SPLIT / VALIDASI)
# ==============================================================================
with tab3:
    st.subheader("🎯 Evaluasi Performa Model Naive Bayes")

    if split_warning:
        st.warning(split_warning)

    if eval_mode == "Train-Test Split (Uji pada Data Testing)":
        st.info(
            f"Model dilatih menggunakan **{len(X_train)} data training** ({100 - int(test_size * 100)}%) "
            f"dan diuji secara murni pada **{len(X_test)} data testing** ({int(test_size * 100)}%)."
        )
    else:
        st.info(
            f"Mode **Full Training** aktif: Model dilatih dan dievaluasi pada seluruh **{len(X_train)} data**."
        )

    acc = accuracy_score(y_test, y_pred_test)
    prec = precision_score(y_test, y_pred_test, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred_test, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred_test, average="weighted", zero_division=0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy (Akurasi)", f"{acc * 100:.2f}%")
    m2.metric("Precision (Weighted)", f"{prec * 100:.2f}%")
    m3.metric("Recall (Weighted)", f"{rec * 100:.2f}%")
    m4.metric("F1-Score (Weighted)", f"{f1 * 100:.2f}%")

    st.divider()
    col_ev1, col_ev2 = st.columns([1, 1.3])

    with col_ev1:
        st.markdown("**Confusion Matrix (Data Uji)**")
        cm = confusion_matrix(y_test, y_pred_test, labels=model.classes_)
        fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.2))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=model.classes_,
            yticklabels=model.classes_,
            cbar=False,
            annot_kws={"size": 13, "weight": "bold"},
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Prediksi Model", fontweight="bold")
        ax_cm.set_ylabel("Kelas Aktual", fontweight="bold")
        ax_cm.set_title("Confusion Matrix", fontweight="bold")
        st.pyplot(fig_cm)

    with col_ev2:
        st.markdown("**Classification Report per Kelas**")
        report_dict = classification_report(y_test, y_pred_test, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report_dict).transpose().round(4)
        st.dataframe(report_df, width="stretch")

    st.divider()
    st.markdown("**🔍 Detail Hasil Prediksi pada Data Testing**")
    test_result_df = X_test.copy()
    test_result_df[f"Aktual ({target_col})"] = y_test.values
    test_result_df["Prediksi_Model"] = y_pred_test
    test_result_df["Status_Prediksi"] = np.where(
        test_result_df[f"Aktual ({target_col})"] == test_result_df["Prediksi_Model"],
        "✅ Benar",
        "❌ Salah",
    )

    for idx, cls_name in enumerate(model.classes_):
        test_result_df[f"Prob_{cls_name}"] = np.round(y_prob_test[:, idx], 4)

    st.dataframe(test_result_df, width="stretch")


# ==============================================================================
# TAB 4: MESIN PREDIKSI (INPUT DATA BARU)
# ==============================================================================
with tab4:
    st.subheader("🤖 Mesin Prediksi Naive Bayes (Simulasi Data Baru)")
    st.write(
        "Masukkan nilai untuk setiap variabel prediktor di bawah ini. "
        "Form otomatis menyesuaikan tipe data (dropdown untuk data kategorik dan input angka untuk data kontinu)."
    )

    with st.form("prediction_form"):
        input_data = {}
        form_cols = st.columns(2)

        for idx, col in enumerate(feature_cols):
            with form_cols[idx % 2]:
                if col in cat_cols:
                    unique_vals = sorted(df_clean[col].astype(str).unique().tolist())
                    input_data[col] = st.selectbox(
                        f"Pilih {col} (Kategorik):",
                        options=unique_vals,
                        key=f"pred_input_{col}",
                    )
                else:
                    min_val = float(df_clean[col].min())
                    max_val = float(df_clean[col].max())
                    mean_val = float(df_clean[col].mean())
                    input_data[col] = st.number_input(
                        f"Masukkan {col} (Kontinu | Rentang: {min_val:.2f} - {max_val:.2f}):",
                        value=round(mean_val, 2),
                        step=0.1,
                        key=f"pred_input_{col}",
                    )

        submitted = st.form_submit_button("🚀 Hitung Prediksi Naive Bayes", type="primary", width="stretch")

    if submitted:
        input_df = pd.DataFrame([input_data])
        pred_class = model.predict(input_df)[0]
        pred_probs = model.predict_proba(input_df)[0]

        st.divider()
        st.markdown("### 📌 Hasil Klasifikasi")

        res_col1, res_col2 = st.columns([1, 1.5])
        with res_col1:
            st.success(f"### Prediksi Kelas: **{pred_class}**")
            max_prob = float(np.max(pred_probs)) * 100
            st.metric("Tingkat Keyakinan (Posterior Probability)", f"{max_prob:.2f}%")
            st.write("**Data yang Dimasukkan:**")
            st.dataframe(input_df.T.rename(columns={0: "Nilai Input"}), width="stretch")

        with res_col2:
            st.markdown("**Distribusi Probabilitas Posterior P(Kelas | Data Input):**")
            prob_df = pd.DataFrame({
                "Kelas": model.classes_,
                "Probabilitas": pred_probs,
                "Persentase (%)": np.round(pred_probs * 100, 2),
            }).sort_values(by="Probabilitas", ascending=False)

            st.dataframe(prob_df, width="stretch", hide_index=True)

            fig_p, ax_p = plt.subplots(figsize=(6, 3.2))
            sns.barplot(
                data=prob_df,
                x="Persentase (%)",
                y="Kelas",
                palette="viridis",
                hue="Kelas",
                legend=False,
                ax=ax_p,
            )
            for container in ax_p.containers:
                ax_p.bar_label(container, fmt="%.2f%%", padding=4, fontweight="bold")
            ax_p.set_xlim(0, 115)
            ax_p.set_title("Perbandingan Peluang Antar Kelas", fontweight="bold")
            st.pyplot(fig_p)
