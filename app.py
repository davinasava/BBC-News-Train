import re
import joblib
import gradio as gr
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_bbc_news.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "File model_bbc_news.pkl belum ditemukan. "
        "Ekspor model dari Google Colab, lalu letakkan file tersebut "
        "di folder yang sama dengan app.py."
    )

model = joblib.load(MODEL_PATH)

def preprocessing_teks(teks):
    teks = str(teks).lower()
    teks = re.sub(r"http\S+|www\S+", " ", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks

def klasifikasi_berita(teks):
    if not teks or not teks.strip():
        return "Silakan masukkan teks berita terlebih dahulu."

    teks_bersih = preprocessing_teks(teks)
    prediksi = model.predict([teks_bersih])[0]

    # Tampilkan probabilitas jika model mendukung predict_proba
    if hasattr(model, "predict_proba"):
        probabilitas = model.predict_proba([teks_bersih])[0]
        keyakinan = float(max(probabilitas)) * 100
        return f"Kategori berita: {prediksi}\nTingkat keyakinan model: {keyakinan:.2f}%"

    return f"Kategori berita: {prediksi}"

with gr.Blocks(theme=gr.themes.Soft(), title="BBC News Classification") as demo:
    gr.Markdown(
        """
        # BBC News Classification
        ### Klasifikasi Kategori Berita Menggunakan Random Forest

        Masukkan teks artikel berita berbahasa Inggris. Sistem akan
        memprediksi kategori berita berdasarkan model yang telah dilatih
        menggunakan dataset BBC News.
        """
    )

    with gr.Row():
        with gr.Column():
            input_teks = gr.Textbox(
                label="Teks berita",
                placeholder="Tempelkan isi artikel berita di sini...",
                lines=10
            )
            tombol = gr.Button("Klasifikasikan Berita", variant="primary")
            bersihkan = gr.Button("Hapus teks")
        with gr.Column():
            output = gr.Textbox(
                label="Hasil klasifikasi",
                lines=4,
                interactive=False
            )
            gr.Markdown(
                """
                **Kategori yang dikenali:**
                - Business
                - Entertainment
                - Politics
                - Sport
                - Tech
                """
            )

    tombol.click(klasifikasi_berita, inputs=input_teks, outputs=output)
    input_teks.submit(klasifikasi_berita, inputs=input_teks, outputs=output)
    bersihkan.click(lambda: ("", ""), outputs=[input_teks, output])

    gr.Markdown(
        """
        ---
        **Keterangan:** Aplikasi ini merupakan demonstrasi model klasifikasi
        berita untuk tugas Sistem Cerdas. Hasil prediksi bergantung pada
        kualitas model dan teks yang dimasukkan.
        """
    )

if __name__ == "__main__":
    demo.launch()
