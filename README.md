# BBC News Classification — Streamlit

Aplikasi web untuk mengklasifikasikan teks berita ke dalam kategori BBC News.

## File yang diperlukan

Repository GitHub harus memiliki file berikut pada folder utama:

- `app.py`
- `requirements.txt`
- `model_bbc_news.pkl` — model hasil pelatihan dari Google Colab

> File model tidak disertakan dalam ZIP ini karena harus diekspor dari notebook milik pengguna.

## 1. Ekspor model dari Google Colab

Jalankan pada notebook yang memiliki variabel model terbaik. Sesuaikan nama variabel jika bukan `model_terbaik`.

```python
import joblib
from google.colab import files

joblib.dump(model_terbaik, "model_bbc_news.pkl")
files.download("model_bbc_news.pkl")
```

Pastikan `model_terbaik` adalah pipeline lengkap yang dapat menerima teks berita mentah melalui `predict()` (misalnya pipeline TF-IDF + classifier). Jika vectorizer dan classifier disimpan terpisah, keduanya perlu digabungkan menjadi satu pipeline sebelum diekspor.

## 2. Buat repository GitHub

1. Buka GitHub melalui Chrome dan buat repository baru, misalnya `bbc-news-classification`.
2. Pilih **Add file → Upload files**.
3. Unggah `app.py`, `requirements.txt`, dan `model_bbc_news.pkl`.
4. Pastikan ketiganya berada di folder utama repository.
5. Klik **Commit changes**.

## 3. Deploy ke Streamlit Community Cloud

1. Buka https://share.streamlit.io/
2. Masuk menggunakan akun GitHub.
3. Klik **Create app**.
4. Pilih repository yang berisi file tadi.
5. Pilih branch `main` (atau branch yang digunakan).
6. Isi Main file path dengan `app.py`.
7. Klik **Deploy**.

## Catatan penting

- Aplikasi ini menggunakan **Streamlit**, bukan Gradio.
- Jangan menjalankan aplikasi ini pada Hugging Face Space dengan SDK Gradio.
- Jika model gagal dimuat karena perbedaan versi scikit-learn, cek versi scikit-learn di Colab dengan `import sklearn; print(sklearn.__version__)`, lalu samakan versi pada `requirements.txt`.
- Model `.pkl`/joblib hanya boleh dimuat jika berasal dari sumber tepercaya.
