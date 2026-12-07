import streamlit as st
import joblib
from pathlib import Path

# -------------------------------------------------
# BBC NEWS CLASSIFICATION - STREAMLIT
# Letakkan model_bbc_news.pkl satu folder dengan app.py
# -------------------------------------------------

st.set_page_config(
    page_title="BBC News Classification",
    page_icon="📰",
    layout="centered"
)

MODEL_PATH = Path(__file__).parent / "model_bbc_news.pkl"


@st.cache_resource
def load_model(path):
    return joblib.load(path)


st.title("📰 BBC News Classification")
st.write(
    "Aplikasi klasifikasi kategori berita BBC menggunakan model "
    "Machine Learning yang telah dilatih."
)
st.caption("Kategori: Business • Entertainment • Politics • Sport • Tech")

if not MODEL_PATH.exists():
    st.error("File model belum ditemukan.")
    st.markdown(
        """
        **Yang perlu dilakukan:**
        1. Ekspor model dari Google Colab dengan nama `model_bbc_news.pkl`.
        2. Unggah file tersebut ke repository GitHub yang sama dengan `app.py`.
        3. Pastikan file berada di folder utama repository, bukan di dalam subfolder.
        4. Setelah itu, Streamlit Cloud akan memperbarui aplikasi.
        """
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error("Model gagal dimuat.")
    st.code(str(exc))
    st.info(
        "Pastikan file model dibuat dengan versi scikit-learn yang kompatibel "
        "dengan versi pada requirements.txt."
    )
    st.stop()

st.subheader("Masukkan Berita")
news_text = st.text_area(
    "Teks berita",
    height=220,
    placeholder="Tempelkan teks berita yang ingin diklasifikasikan di sini..."
)

if st.button("Klasifikasikan Berita", type="primary", use_container_width=True):
    if not news_text.strip():
        st.warning("Silakan masukkan teks berita terlebih dahulu.")
    else:
        try:
            # Model diasumsikan berupa pipeline yang sudah mencakup
            # tahapan vectorizer/preprocessing dan classifier.
            prediction = model.predict([news_text])[0]

            st.success("Klasifikasi berhasil!")
            st.markdown("### Hasil Prediksi")
            st.header(str(prediction))

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([news_text])[0]
                classes = getattr(model, "classes_", None)

                if classes is not None:
                    st.markdown("### Tingkat keyakinan model")
                    for label, probability in sorted(
                        zip(classes, probabilities),
                        key=lambda item: item[1],
                        reverse=True
                    ):
                        st.write(f"**{label}** — {probability * 100:.2f}%")
                        st.progress(float(probability))
        except Exception as exc:
            st.error("Teks berita gagal diprediksi oleh model.")
            st.code(str(exc))
            st.info(
                "Pastikan model yang diunggah adalah model pipeline hasil "
                "pelatihan yang menerima teks berita mentah melalui `predict()`."
            )

st.divider()
st.caption("Proyek Sistem Cerdas | Klasifikasi Kategori Berita BBC")
