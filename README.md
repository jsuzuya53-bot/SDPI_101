# Optimasi Urutan Penjadwalan (Job Sequencing) untuk Mengurangi Keterlambatan pada Hybrid Manufacturing System

## Deskripsi Proyek

Proyek ini mengimplementasikan optimasi urutan penjadwalan (Job Sequencing Optimization) untuk mengurangi keterlambatan pada Hybrid Manufacturing System (HMS). HMS mengintegrasikan proses manufaktur aditif dan subtraktif.

## Dataset

Dataset mencakup data perencanaan produksi dan optimasi dari Hybrid Manufacturing Systems, termasuk:
- Operasi mesin (Additive, Subtractive, Hybrid)
- Penggunaan material dan waktu pemrosesan
- Konsumsi energi
- Data penjadwalan (Scheduled vs Actual)
- Status pekerjaan dan kategori optimasi

### Variabel Target (Optimization_Category)
| Kategori | Range Efisiensi | Deskripsi |
|----------|----------------|-----------|
| Low Efficiency | 0-40 | Keterlambatan tinggi, banyak kegagalan |
| Moderate Efficiency | 41-70 | Dapat diterima tetapi suboptimal |
| High Efficiency | 71-90 | Teroptimasi dengan inefisiensi minor |
| Optimal Efficiency | 91-100 | Skenario terbaik, keterlambatan minimal |

## Struktur Proyek

```
SDPI_101/
├── README.md
├── requirements.txt
├── data/
│   └── generate_dataset.py          # Script untuk generate dataset sintetis
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Modul loading & preprocessing data
│   ├── eda.py                       # Exploratory Data Analysis
│   ├── delay_analysis.py            # Analisis keterlambatan
│   ├── job_sequencing.py            # Algoritma optimasi penjadwalan
│   └── visualization.py            # Modul visualisasi
├── main.py                          # Script utama menjalankan seluruh pipeline
└── output/                          # Folder output (grafik & laporan)
```

## Algoritma Optimasi yang Diimplementasikan

1. **Shortest Processing Time (SPT)** - Memprioritaskan job dengan waktu proses terpendek
2. **Earliest Due Date (EDD)** - Memprioritaskan job berdasarkan deadline terdekat
3. **Weighted Shortest Job First (WSJF)** - Mempertimbangkan bobot prioritas dan waktu proses
4. **Genetic Algorithm (GA)** - Metaheuristik untuk optimasi urutan global
5. **Priority-based Scheduling** - Berdasarkan kategori efisiensi dan ketersediaan mesin

## Cara Menjalankan

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate dataset (jika belum ada)
python data/generate_dataset.py

# 3. Jalankan analisis lengkap
python main.py
```

## Output

- Grafik perbandingan algoritma penjadwalan
- Analisis keterlambatan sebelum dan sesudah optimasi
- Rekomendasi urutan penjadwalan optimal
- Laporan metrik performa (makespan, total tardiness, average flow time)

## Teknologi

- Python 3.8+
- Pandas, NumPy (manipulasi data)
- Matplotlib, Seaborn (visualisasi)
- Scikit-learn (machine learning untuk prediksi)
- SciPy (optimasi)
