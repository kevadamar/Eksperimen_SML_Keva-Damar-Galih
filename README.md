# SML-Dicoding

Proyek Sentimen Machine Learning (SML) untuk analisis ulasan aplikasi Grab dari Google Play Store. Proyek ini mencakup pengumpulan data, preprocessing, dan analisis sentimen menggunakan Machine Learning.

## Deskripsi

Proyek ini mengimplementasikan pipeline Machine Learning untuk menganalisis sentimen ulasan pengguna aplikasi Grab. Data dikumpulkan melalui web scraping dari Google Play Store dan diproses untuk analisis lebih lanjut.

### Sumber Data

- **Platform**: Google Play Store
- **Aplikasi**: Grab (com.grabtaxi.passenger)
- **Jumlah Data**: 20.000 ulasan
- **Bahasa**: Indonesia (id)

## Teknologi

Project ini menggunakan teknologi berikut:

- **Python 3.12**
- **Libraries Utama**:
  - `pandas` - Manipulasi dan analisis data
  - `numpy` - Komputasi numerik
  - `scikit-learn` - Machine Learning (TF-IDF, SVM)
  - `nltk` - Natural Language Processing
  - `Sastrawi` - Stemming bahasa Indonesia
  - `google-play-scraper` - Scraping data dari Google Play Store
  - `matplotlib` & `seaborn` - Visualisasi data
  - `wordcloud` - Visualisasi word cloud

## Struktur Project

```
SML-Dicoding/
├── .github/
│   └── workflows/
│       └── data_pipeline.yml      # GitHub Actions workflow
├── data_raw/                      # Data mentah
│   ├── grab_reviews.csv           # Ulasan Grab (20k records)
│   └── kamus_normalisasi_kata_kata_baku.csv
├── preprocessing/
│   ├── automate_Keva-Damar-Galih.py
│   ├── Eksperimen_MSML_Keva-Damar-Galih.ipynb
│   └── dataset_preprocessing/
│       └── grab_reviews_cleaned.csv
├── requirements.txt               # Dependensi Python
└── README.md
```

## Instalasi

1. Clone repository ini:
```bash
git clone https://github.com/kevadamar/SML-Dicoding.git
cd SML-Dicoding
```

2. Buat virtual environment (opsional tapi disarankan):
```bash
python -m venv .venv
source .venv/bin/activate  # Untuk Linux/Mac
# atau
.venv\Scripts\activate     # Untuk Windows
```

3. Install dependensi:
```bash
pip install -r requirements.txt
```

4. Download NLTK data:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

## Data Preprocessing

Proyek ini melakukan preprocessing teks dengan langkah-langkah berikut:

1. **Text Cleaning** - Menghapus mentions, hashtags, links, numbers, dan punctuation
2. **Case Folding** - Mengubah semua karakter menjadi huruf kecil
3. **Normalisasi Kata** - Mengubah kata-kata tidak baku menjadi kata baku
4. **Tokenization** - Memecah teks menjadi token (kata-kata)
5. **Stopword Removal** - Menghapus kata-kata umum (stopwords) Bahasa Indonesia & Inggris
6. **Stemming** - Menghapus imbuhan kata menggunakan Sastrawi

## Penggunaan

### Menjalankan Script Preprocessing

```bash
python preprocessing/automate_Keva-Damar-Galih.py
```

### Menggunakan Jupyter Notebook

```bash
jupyter notebook preprocessing/Eksperimen_MSML_Keva-Damar-Galih.ipynb
```

## CI/CD Pipeline

Proyek ini menggunakan GitHub Actions untuk automated preprocessing:

- **Trigger**: Push ke branch `main`
- **Environment**: Ubuntu Latest dengan Python 3.12
- **Proses**:
  1. Checkout repository
  2. Setup Python environment
  3. Install dependencies dari `requirements.txt`
  4. Jalankan script preprocessing
  5. Commit dan push hasil preprocessing

## Kontributor

- **Keva Damar Galih** - Developer

## Lisensi

Proyek ini dikembangkan sebagai bagian dari submission Membangun Sistem Machine Learning - Dicoding Academy.

## Referensi

- [Dicoding Academy](https://www.dicoding.com/)
- [Google Play Scraper Documentation](https://pypi.org/project/google-play-scraper/)
- [Sastrawi Documentation](https://github.com/har07/Sastrawi)
