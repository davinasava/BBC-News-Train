# BBC News Classification Website

Website sederhana untuk memprediksi kategori berita BBC News menggunakan model Random Forest + TF-IDF yang sudah dilatih di Google Colab.

## Isi folder
- `app.py` — kode website Gradio.
- `requirements.txt` — pustaka yang diperlukan.
- `model_bbc_news.pkl` — **harus diekspor dari Google Colab milik Anda** dan diletakkan di folder ini.

## 1. Ekspor model dari Google Colab
Jalankan setelah tahap Modeling selesai dan variabel `model_terbaik` sudah tersedia:

```python
import joblib
from google.colab import files

joblib.dump(model_terbaik, "model_bbc_news.pkl")
files.download("model_bbc_news.pkl")
```

Salin file `model_bbc_news.pkl` yang terunduh ke folder yang sama dengan `app.py`.

## 2. Instalasi
Buka terminal/Command Prompt pada folder ini, lalu jalankan:

```bash
python -m pip install -r requirements.txt
```

## 3. Jalankan website

```bash
python app.py
```

Buka alamat lokal yang ditampilkan Gradio (biasanya `http://127.0.0.1:7860`).

## Catatan
File model tidak disertakan dalam paket ini karena model harus berasal dari hasil pelatihan dataset Anda sendiri di Google Colab. Website akan menampilkan pesan error yang jelas jika `model_bbc_news.pkl` belum diletakkan di folder.
