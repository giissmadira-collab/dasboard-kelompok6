import json
from pathlib import Path

import pandas as pd
import streamlit as st

from model_utils import KAT, KELAS, NUM, TARGET, buat_model, muat_data

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Dashboard Kesulitan Belajar", page_icon="📊", layout="wide")

LABEL = {
    "age": "Usia (tahun)", "gender": "Gender",
    "study_hours_per_week": "Jam belajar per minggu", "attendance_percent": "Kehadiran (%)",
    "assignments_completed": "Tugas diselesaikan", "learning_platform_logins": "Login platform belajar",
}
WARNA = {"Rendah": "#2a9d8f", "Sedang": "#e9c46a", "Tinggi": "#e76f51"}


@st.cache_data
def muat():
    return muat_data(BASE / "dataset_final.csv"), json.loads((BASE / "model_meta.json").read_text())


@st.cache_resource
def latih(_df):
    # Dataset hanya 20 baris -> model dilatih saat aplikasi dibuka (tanpa file pickle, bebas masalah versi)
    return buat_model().fit(_df[NUM + KAT], _df[TARGET])


df, meta = muat()
model = latih(df)

st.title("📊 Dashboard Prediksi Tingkat Kesulitan Belajar Mahasiswa")
st.caption("Proyek Akhir Data Science · Kelompok 6 · Model: Random Forest (Pipeline lengkap)")
st.warning(f"Model dilatih pada hanya {len(df)} baris data contoh. Hasil bersifat demonstrasi pembelajaran, "
           "bukan alat pengambil keputusan terhadap mahasiswa nyata.")

tab1, tab2, tab3 = st.tabs(["🔮 Prediksi", "🔎 Eksplorasi Data", "📏 Performa Model"])

# ---------------- Tab 1: Prediksi ----------------
with tab1:
    st.sidebar.header("Input Data Mahasiswa")
    nilai = {}
    for f in NUM:
        lo, hi = int(df[f].min()), int(df[f].max())
        nilai[f] = st.sidebar.slider(LABEL[f], lo, hi, int(round(df[f].median())))
    nilai["gender"] = st.sidebar.selectbox(LABEL["gender"], sorted(df["gender"].unique()))
    st.sidebar.caption("Rentang slider dibatasi pada rentang data latih agar model tidak mengekstrapolasi.")

    baru = pd.DataFrame([nilai], columns=NUM + KAT)
    proba = model.predict_proba(baru)[0]
    nama = [KELAS[int(c)] for c in model.classes_]
    hasil = nama[int(proba.argmax())]

    c1, c2 = st.columns([1, 2])
    c1.metric("Tingkat kesulitan (prediksi)", hasil)
    c1.caption(f"Keyakinan model: {proba.max():.0%}")
    {"Tinggi": c1.error, "Sedang": c1.warning, "Rendah": c1.success}[hasil](
        {"Tinggi": "Berisiko mengalami kesulitan tinggi — pertimbangkan pendampingan.",
         "Sedang": "Kesulitan tingkat sedang — perlu dipantau.",
         "Rendah": "Kesulitan rendah."}[hasil])
    c2.write("**Probabilitas tiap kelas**")
    c2.bar_chart(pd.Series(proba, index=nama, name="probabilitas"))

    st.write("**Input Anda vs rata-rata tiap kelas**")
    rata = df.groupby("kelas")[NUM].mean().reindex(KELAS)
    rata.loc["Input Anda"] = [nilai[f] for f in NUM]
    st.dataframe(rata.rename(columns=LABEL).round(1), use_container_width=True)

# ---------------- Tab 2: Eksplorasi ----------------
with tab2:
    k = st.columns(4)
    k[0].metric("Jumlah mahasiswa", len(df))
    for col, kl in zip(k[1:], KELAS):
        col.metric(f"Kelas {kl}", int((df["kelas"] == kl).sum()))

    g1, g2 = st.columns(2)
    g1.write("**Distribusi tingkat kesulitan**")
    g1.bar_chart(df["kelas"].value_counts().reindex(KELAS))
    g2.write("**Rata-rata fitur per kelas**")
    g2.dataframe(df.groupby("kelas")[NUM].mean().reindex(KELAS).rename(columns=LABEL).round(1),
                 use_container_width=True)

    st.write("**Scatter plot antar fitur**")
    s1, s2 = st.columns(2)
    fx = s1.selectbox("Sumbu X", NUM, index=1, format_func=LABEL.get)
    fy = s2.selectbox("Sumbu Y", NUM, index=2, format_func=LABEL.get)
    st.scatter_chart(df, x=fx, y=fy, color="kelas", size=60)

    st.write("**Korelasi antar fitur numerik**")
    st.dataframe(df[NUM].corr().rename(index=LABEL, columns=LABEL).round(2)
                 .style.background_gradient(cmap="coolwarm", vmin=-1, vmax=1), use_container_width=True)
    st.caption("Fitur perilaku saling berkorelasi sangat kuat (r ≈ 0,94–0,99): hampir satu faktor 'keterlibatan'.")
    with st.expander("Lihat dataset final"):
        st.dataframe(df.drop(columns="kelas"), use_container_width=True)

# ---------------- Tab 3: Performa ----------------
with tab3:
    rf, dm = meta["Random Forest"], meta["Baseline (kelas mayoritas)"]
    m = st.columns(4)
    m[0].metric("Macro-F1 (CV) RF", f"{rf['f1_macro']:.3f}", f"± {rf['f1_macro_std']:.3f}", delta_color="off")
    m[1].metric("Macro-F1 baseline", f"{dm['f1_macro']:.3f}")
    m[2].metric("Balanced accuracy RF", f"{rf['balanced_accuracy']:.3f}")
    m[3].metric("Recall kelas Tinggi", f"{meta['recall_tinggi_oof']:.2f}")

    tabel = pd.DataFrame({
        "Kriteria SMART": ["Macro-F1 CV ≥ 0,70", "Recall kelas Tinggi ≥ 0,70", "Selisih vs baseline > 0,10"],
        "Hasil": [rf["f1_macro"], meta["recall_tinggi_oof"], rf["f1_macro"] - dm["f1_macro"]],
        "Tercapai": ["✅" if rf["f1_macro"] >= .70 else "❌", "✅" if meta["recall_tinggi_oof"] >= .70 else "❌",
                     "✅" if rf["f1_macro"] - dm["f1_macro"] > .10 else "❌"]})
    st.dataframe(tabel.round(3), hide_index=True, use_container_width=True)

    st.write("**Pentingnya fitur (Random Forest)**")
    imp = pd.Series(model.named_steps["clf"].feature_importances_,
                    index=[LABEL[f] for f in NUM + KAT]).sort_values()
    st.bar_chart(imp)
    st.caption("Karena fitur sangat berkorelasi, pentingnya fitur terbagi di antara fitur 'kembar'; "
               "jangan ditafsirkan sebagai hubungan sebab-akibat. Data hanya 20 baris, kelas Tinggi hanya 3.")
