# Eksperimen_SML_Keva-Damar-Galih

Kriteria 1 submission *Membangun Sistem Machine Learning* (Dicoding).

```
Eksperimen_SML_Keva-Damar-Galih
├── .github/workflows/preprocessing.yml        # GitHub Actions: preprocessing otomatis
├── namadataset_raw/pendapatan_pengeluaran_tangerang.csv
└── preprocessing
    ├── Eksperimen_Keva-Damar-Galih.ipynb      # eksperimen manual (template MSML)
    ├── automate_Keva-Damar-Galih.py           # versi otomatis dari notebook
    └── namadataset_preprocessing/{train,test}.csv
```

Menjalankan secara lokal:

```bash
pip install pandas scikit-learn
python preprocessing/automate_Keva-Damar-Galih.py
```

Workflow berjalan setiap ada push ke `main` yang mengubah dataset/skrip, atau manual lewat tab **Actions → Preprocessing → Run workflow**.
