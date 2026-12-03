import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Aplikasi Klasifikasi Naive Bayes",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Aplikasi Klasifikasi Naive Bayes")
st.markdown("""
Aplikasi ini memungkinkan Anda melakukan klasifikasi data menggunakan algoritma **Naive Bayes** 
(Gaussian, Multinomial, dan Bernoulli). Anda dapat menggunakan dataset bawaan (*Iris* / *Play Tennis*) 
atau mengunggah file **CSV** Anda sendiri.
""")

# Sidebar untuk pengaturan
st.sidebar.header("⚙️ Pengaturan Model & Data")

data_source = st.sidebar.radio(
    "Pilih Sumber Data:",
    ("Dataset Contoh (Play Tennis)", "Dataset Contoh (Iris)", "Upload File CSV")
)

df = None

# 1. Memuat Data
if data_source == "Dataset Contoh (Play Tennis)":
    data = {
        'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast', 
                    'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast', 'Overcast', 'Rain'],
        'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Cool', 
                        'Mild', 'Cool', 'Mild', 'Mild', 'Mild', 'Hot', 'Mild'],
        'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal', 
                     'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'High'],
        'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 
                 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Strong'],
        'PlayTennis': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 
                       'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
    }
    df = pd.DataFrame(data)
elif data_source == "Dataset Contoh (Iris)":
    from sklearn.datasets import load_iris
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['Species'] = [iris.target_names[i] for i in iris.target]
else:
    uploaded_file = st.sidebar.file_uploader("Unggah file CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Gagal membaca file CSV: {e}")

# Jika data berhasil dimuat
if df is not None:
    st.subheader("1. Pratinjau Dataset")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(df.head(10), use_container_width=True)
    with col2:
        st.write("**Informasi Dataset:**")
        st.write(f"- Jumlah Baris: `{df.shape[0]}`")
        st.write(f"- Jumlah Kolom: `{df.shape[1]}`")
        missing_vals = df.isnull().sum().sum()
        st.write(f"- Missing Values: `{missing_vals}`")
        if missing_vals > 0:
            st.warning("Dataset memiliki nilai kosong (NaN). Baris dengan nilai kosong akan dihapus otomatis.")
            df = df.dropna()

    st.divider()

    # 2. Pemilihan Fitur & Target
    st.subheader("2. Konfigurasi Fitur (X) dan Target (y)")
    all_columns = df.columns.tolist()

    col_feat, col_target = st.columns(2)
    with col_target:
        target_col = st.selectbox("Pilih Kolom Target (Label):", all_columns, index=len(all_columns) - 1)
    with col_feat:
        available_features = [col for col in all_columns if col != target_col]
        feature_cols = st.multiselect(
            "Pilih Kolom Fitur (Prediktor):",
            available_features,
            default=available_features
        )

    if len(feature_cols) == 0:
        st.warning("Silakan pilih minimal satu kolom fitur untuk melanjutkan.")
    else:
        # Pengaturan Model di Sidebar
        nb_type = st.sidebar.selectbox(
            "Jenis Algoritma Naive Bayes:",
            ("GaussianNB (Data Numerik/Kontinu)", "MultinomialNB (Data Diskrit/Frekuensi)", "BernoulliNB (Data Biner)")
        )
        test_size = st.sidebar.slider("Proporsi Data Uji (Test Size):", 0.1, 0.5, 0.2, 0.05)
        random_state = st.sidebar.number_input("Random State:", min_value=0, max_value=999, value=42)

        # Preprocessing Data (Encoding untuk data kategorikal)
        X_raw = df[feature_cols].copy()
        y_raw = df[target_col].copy()

        encoders = {}
        X_encoded = pd.DataFrame()

        for col in feature_cols:
            if X_raw[col].dtype == 'object' or str(X_raw[col].dtype) == 'category':
                le = LabelEncoder()
                X_encoded[col] = le.fit_transform(X_raw[col].astype(str))
                encoders[col] = le
            else:
                X_encoded[col] = X_raw[col]

        target_encoder = None
        if y_raw.dtype == 'object' or str(y_raw.dtype) == 'category':
            target_encoder = LabelEncoder()
            y_encoded = target_encoder.fit_transform(y_raw.astype(str))
            class_names = target_encoder.classes_.tolist()
        else:
            y_encoded = y_raw.values
            class_names = [str(c) for c in np.unique(y_encoded)]

        # Split Data
        X_train, X_test, y_train, y_test = train_test_split(
            X_encoded, y_encoded, test_size=test_size, random_state=random_state
        )

        # Inisialisasi Model
        if "GaussianNB" in nb_type:
            model = GaussianNB()
        elif "MultinomialNB" in nb_type:
            model = MultinomialNB()
        else:
            model = BernoulliNB()

        # Pelatihan Model
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)

            st.divider()
            st.subheader("3. Hasil Evaluasi Model")

            m1, m2, m3 = st.columns(3)
            m1.metric("Akurasi Model", f"{acc * 100:.2f}%")
            m2.metric("Jumlah Data Latih", f"{len(X_train)} baris")
            m3.metric("Jumlah Data Uji", f"{len(X_test)} baris")

            tab1, tab2 = st.tabs(["📉 Confusion Matrix", "📋 Classification Report"])

            with tab1:
                cm = confusion_matrix(y_test, y_pred)
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.heatmap(
                    cm,
                    annot=True,
                    fmt='d',
                    cmap='Blues',
                    xticklabels=class_names,
                    yticklabels=class_names,
                    ax=ax
                )
                ax.set_xlabel("Prediksi")
                ax.set_ylabel("Aktual")
                ax.set_title("Confusion Matrix")
                st.pyplot(fig)

            with tab2:
                report = classification_report(
                    y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
                )
                report_df = pd.DataFrame(report).transpose()
                st.dataframe(report_df.style.format("{:.2f}"), use_container_width=True)

            st.divider()

            # 4. Simulasi Prediksi Data Baru
            st.subheader("4. Uji Prediksi Data Baru")
            st.write("Masukkan nilai fitur di bawah ini untuk memprediksi kelas target:")

            with st.form("prediction_form"):
                input_data = {}
                cols_form = st.columns(min(3, len(feature_cols)))

                for idx, col in enumerate(feature_cols):
                    with cols_form[idx % 3]:
                        if col in encoders:
                            options = encoders[col].classes_.tolist()
                            selected_val = st.selectbox(f"{col}:", options, key=f"input_{col}")
                            input_data[col] = encoders[col].transform([selected_val])[0]
                        else:
                            min_val = float(df[col].min())
                            max_val = float(df[col].max())
                            mean_val = float(df[col].mean())
                            num_val = st.number_input(
                                f"{col}:",
                                min_value=min_val - abs(min_val),
                                max_value=max_val + abs(max_val),
                                value=mean_val,
                                key=f"input_{col}"
                            )
                            input_data[col] = num_val

                submitted = st.form_submit_button("🔍 Prediksi Sekarang")

                if submitted:
                    input_df = pd.DataFrame([input_data])
                    pred_encoded = model.predict(input_df)[0]
                    pred_proba = model.predict_proba(input_df)[0]

                    if target_encoder is not None:
                        pred_label = target_encoder.inverse_transform([pred_encoded])[0]
                    else:
                        pred_label = pred_encoded

                    st.success(f"**Hasil Prediksi ({target_col}):** `{pred_label}`")

                    proba_df = pd.DataFrame({
                        "Kelas": class_names,
                        "Probabilitas (%)": np.round(pred_proba * 100, 2)
                    })
                    st.write("**Detail Probabilitas Tiap Kelas:**")
                    st.dataframe(proba_df, use_container_width=True)

        except Exception as e:
            st.error(f"Terjadi kesalahan saat melatih model: {e}")
            st.info("Tips: Pastikan tipe data fitur sesuai dengan varian Naive Bayes (misalnya MultinomialNB tidak menerima nilai negatif).")
else:
    st.info("👈 Silakan pilih dataset contoh atau unggah file CSV melalui menu di sebelah kiri.")
