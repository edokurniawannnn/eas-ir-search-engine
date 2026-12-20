# Sistem Information Retrieval Informasi Gizi & Kesehatan (Kemenkes RI)

Sistem temu kembali informasi (Information Retrieval) berbasis **1.200 artikel edukasi resmi** dari portal *Ayo Sehat* Kementerian Kesehatan RI. Sistem membandingkan performa baseline leksikal (**BM25Okapi**) dengan pendekatan semantik modern (**Dense Retrieval `intfloat/multilingual-e5-base` + FAISS**).

## Fitur Utama
- **Dual-Path Text Preprocessing:** Stemming Sastrawi dengan pelestarian kata negasi medis (`tidak`, `jangan`, `tanpa`) untuk jalur BM25, serta pembersihan semantik utuh untuk jalur Dense Retrieval.
- **Perbandingan Metode Side-by-Side:** Antarmuka web berbasis Streamlit untuk membandingkan peringkat hasil pencarian leksikal dan semantik secara langsung.
- **Sumber Terverifikasi & Disclaimer Medis:** Dilengkapi tautan langsung ke artikel asli Kemenkes RI dan peringatan keamanan medis.

## Ringkasan Hasil Evaluasi (20 Kueri Uji)
| Metode | nDCG@10 | MAP | MRR | P@5 | Latensi Rata-rata | Ukuran Indeks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Leksikal)** | 0.6856 | 0.5488 | 0.8438 | 0.67 | 218.95 ms | 1.77 MB |
| **Dense Retrieval (Multilingual-E5)** | **0.7831** | **0.6363** | **0.9050** | **0.80** | 262.98 ms | 3.47 MB |

## Cara Menjalankan Aplikasi
1. Instal seluruh dependensi:
   ```bash
   pip install -r requirements.txt
