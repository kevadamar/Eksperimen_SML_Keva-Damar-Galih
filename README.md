# Eksperimen_SML_Keva-Damar-Galih

Kriteria 1 kelas *Membangun Sistem Machine Learning* Dicoding. Eksperimen ini menyiapkan data klasifikasi kondisi keuangan rumah tangga Tangerang untuk pelatihan model.

## Dataset dan eksperimen

Dataset mentah berisi 5.000 baris dan 21 kolom. Target awalnya adalah `1` (Terbatas) dan `2` (Cukup). Hasil preprocessing memakai label `0` (Terbatas) dan `1` (Cukup). Sumber asli dan izin publikasi CSV belum tercatat di repositori. [Dataset mentah](namadataset_raw/pendapatan_pengeluaran_tangerang.csv)

Notebook berisi pemuatan data, EDA, lima grafik, dan tahapan preprocessing manual. Kolom `status_keuangan` dikeluarkan karena nilainya identik dengan target. Skrip preprocessing menerapkan tahapan notebook dan menyimpan pembagian train/test 80:20 secara stratified. [Notebook eksperimen](preprocessing/Eksperimen_Keva-Damar-Galih.ipynb) · [Skrip preprocessing](preprocessing/automate_Keva-Damar-Galih.py)

## Struktur repo

```text
Eksperimen_SML_Keva-Damar-Galih
├── .github/workflows/preprocessing.yml
├── namadataset_raw/pendapatan_pengeluaran_tangerang.csv
└── preprocessing
    ├── Eksperimen_Keva-Damar-Galih.ipynb
    ├── automate_Keva-Damar-Galih.py
    └── namadataset_preprocessing/{train,test}.csv
```

## Menjalankan preprocessing

Gunakan Python 3.12.7 seperti di CI. Jalankan dari root repo dengan virtual environment aktif.

```bash
python -m pip install pandas scikit-learn
python preprocessing/automate_Keva-Damar-Galih.py
```

Untuk CSV yang tersedia di repo, hasilnya berisi 4.000 baris train dan 1.000 baris test. Masing-masing memiliki 30 fitur dan satu kolom target. [Train CSV](preprocessing/namadataset_preprocessing/train.csv) · [Test CSV](preprocessing/namadataset_preprocessing/test.csv)

## GitHub Actions

Workflow berjalan saat push ke `main` mengubah dataset mentah, skrip preprocessing, atau file workflow. Jalankan juga secara manual lewat **Actions → Preprocessing → Run workflow**. Workflow mengunggah kedua CSV sebagai artefak `namadataset_preprocessing` dan meng-commit hasil jika isinya berubah. [Konfigurasi workflow](.github/workflows/preprocessing.yml) · [Run Preprocessing yang berhasil](https://github.com/kevadamar/Eksperimen_SML_Keva-Damar-Galih/actions/runs/48661410682)
