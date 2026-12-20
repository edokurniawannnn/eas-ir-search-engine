# Sistem Information Retrieval Informasi Gizi & Kesehatan (Kemenkes RI)

Sistem temu kembali informasi (*Information Retrieval*) berbahasa Indonesia untuk pencarian artikel gizi dan kesehatan berbasis **1.185 artikel bersih** (dari **1.200 artikel mentah**) yang bersumber dari portal resmi **Kementerian Kesehatan RI (`kemkes.go.id`)**. Sistem ini membandingkan pendekatan baseline leksikal (**BM25Okapi**) dengan pendekatan semantik modern (**Dense Retrieval `intfloat/multilingual-e5-base` + FAISS `IndexFlatIP`**).

---

## Fitur Utama

- **Dual-Path Text Preprocessing (`src/preprocess.py`):**
  - **Jalur Leksikal (BM25):** Case folding, penghapusan URL/HTML/tanda baca, penghapusan stopword Sastrawi dengan **pelestarian kata negasi medis** (`tidak`, `bukan`, `jangan`, `tanpa`, `belum`, `kurang`, `lebih`), dan stemming Sastrawi. Pembobotan judul dilakukan **2x** (`judul + judul + isi_artikel`) dengan parameter `k1=1.5, b=0.75`.
  - **Jalur Semantik (Dense Retrieval):** Pembersihan HTML/URL dan spasi tanpa stemming maupun penghapusan stopword agar konteks kalimat tetap utuh, menggunakan prefix resmi E5 (`passage:` untuk dokumen dan `query:` untuk kueri) serta pencarian *exact inner product* (`faiss.IndexFlatIP`) pada vektor ternormalisasi L2.
- **Antarmuka Web Side-by-Side (`app.py`):** Aplikasi web berbasis Streamlit untuk membandingkan peringkat hasil pencarian BM25 dan Dense Retrieval secara berdampingan beserta latensi pencariannya.
- **Evaluasi Terstandar & Reproduksibel (`eval.py` & `src/evaluate.py`):** Evaluasi menggunakan `ir_measures` pada 20 kueri uji (10 Leksikal/Langsung & 10 Semantik/Awam) dengan 315 penilaian relevansi berjenjang (`0`, `1`, `2`) dan **random seed tetap (`SEED = 42`)**.
- **Sumber Terverifikasi & Disclaimer Medis:** Setiap hasil pencarian menyertakan tautan langsung ke artikel asli Kemenkes RI dan peringatan keamanan medis.

---

## Struktur Direktori Proyek

```text
.
├── app.py                                    # Aplikasi web pencarian berbasis Streamlit
├── eval.py                                   # Skrip utama reproduksi evaluasi IR (SEED = 42)
├── requirements.txt                          # Daftar lengkap dependensi Python (pinned versions)
├── README.md                                 # Dokumentasi instalasi, data, seed, dan penggunaan
├── korpus_1200_artikel_kemenkes.csv          # Korpus mentah hasil pengambilan data (1.200 artikel)
├── korpus_1200_artikel_kemenkes_clean.csv    # Korpus bersih siap indeks (1.185 artikel, ID0001-ID1185)
├── korpus_1200_artikel_kemenkes_clean.xlsx   # Versi Excel korpus bersih
├── src/
│   ├── __init__.py
│   ├── preprocess.py                         # Dual-path text preprocessing (BM25 & Dense)
│   ├── indexer.py                            # Pembangun indeks BM25 & FAISS + set_seed(42)
│   ├── retriever.py                          # Mesin pencarian HybridSearchEngine (BM25 & Dense)
│   └── evaluate.py                           # Modul evaluasi berbasis ir_measures (SEED = 42)
├── models/
│   ├── documents.pkl                         # Metadata & isi 1.185 dokumen terindeks
│   ├── bm25_index.pkl                        # Indeks BM25Okapi terkompilasi (~1.77 MB)
│   └── faiss.index                           # Indeks FAISS IndexFlatIP (~3.47 MB)
└── evaluation/
    ├── pooling_kandidat.csv                  # Kandidat dokumen hasil pooling (belum dinilai)
    └── pooling_kandidat_dinilai.csv          # Ground truth / qrels 20 kueri (315 baris berlabel 0/1/2)
```

---

## Daftar Dependensi (`requirements.txt`)

### Prasyarat Sistem
- **Python:** versi `3.12` (diuji pada Python `3.12.5`).
- **RAM:** minimal 4 GB (disarankan 8 GB untuk memuat model `intfloat/multilingual-e5-base`).
- **Koneksi Internet:** dibutuhkan saat instalasi paket dan saat pertama kali mengunduh bobot model Hugging Face (`intfloat/multilingual-e5-base`, ~1,1 GB; setelah terunduh akan tersimpan di cache lokal).

### Pustaka Utama
Seluruh 77 paket beserta versi terkuncinya tercantum pada file [`requirements.txt`](requirements.txt). Ringkasan pustaka inti yang digunakan sistem:

| Pustaka | Versi Terkunci | Fungsi dalam Sistem |
| :--- | :---: | :--- |
| `streamlit` | `1.68.0` | Antarmuka web interaktif untuk demo pencarian (`app.py`) |
| `sentence-transformers` | `6.3.0` | Memuat & menjalankan encoder semantik `intfloat/multilingual-e5-base` |
| `torch` | `2.15.0` | Backend deep learning dan pengaturan seed deterministik PyTorch |
| `transformers` | `5.27.1` | Arsitektur model Transformer & tokenizer untuk E5 |
| `faiss-cpu` | `1.16.1` | Pencarian vektor dense eksak (`IndexFlatIP`) |
| `rank-bm25` | `0.2.2` | Implementasi baseline leksikal `BM25Okapi` |
| `PySastrawi` | `1.2.1` | Stemmer dan daftar stopword Bahasa Indonesia |
| `ir_measures` | `0.4.3` | Perhitungan metrik evaluasi IR (`nDCG@10`, `MAP`, `MRR`, `P@5`) |
| `pytrec_eval-terrier` | `0.5.11` | Backend evaluasi standar TREC untuk `ir_measures` |
| `pandas` | `3.1.2` | Pengolahan korpus CSV dan dataset qrels evaluasi |
| `numpy` | `2.5.5` | Operasi array numerik dan pengurutan skor relevansi |
| `requests` | `2.34.2` | Pengambilan data HTTP saat akuisisi artikel dari portal Kemenkes |

---

## Cara Instalasi

### 1. Clone Repositori
```bash
git clone https://github.com/edokurniawannnn/eas-ir-search-engine.git
cd eas-ir-search-engine
```

### 2. Buat dan Aktifkan Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt / CMD):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instal Seluruh Dependensi
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Pengambilan Data & Pembersihan Korpus

### Ringkasan Dataset yang Tersedia
Untuk menjamin hasil eksperimen dapat direproduksi secara persis tanpa terpengaruh perubahan konten situs web di masa mendatang, korpus hasil akuisisi dan data evaluasi telah disertakan langsung di repositori:

1. **Korpus Mentah (`korpus_1200_artikel_kemenkes.csv`):** 1.200 artikel dari portal resmi Kementerian Kesehatan RI (`https://kemkes.go.id`) yang dikumpulkan menggunakan 7 kata kunci pencarian topik gizi & kesehatan:
   - `asi eksklusif` (968 artikel)
   - `gizi` (112 artikel)
   - `stunting` (82 artikel)
   - `makanan bergizi` (27 artikel)
   - `nutrisi` (6 artikel)
   - `gizi seimbang` (3 artikel)
   - `anemia` (2 artikel)
2. **Korpus Bersih (`korpus_1200_artikel_kemenkes_clean.csv`):** 1.185 artikel (`ID0001`–`ID1185`) setelah dilakukan:
   - Penghapusan 15 halaman non-artikel/PPID/infografis (seperti `INFORMASI BERKALA`, `INFORMASI SETIAP SAAT`, lembar komitmen/infografis singkat).
   - Pembersihan duplikasi paragraf isi, tag HTML, spasi berlebih, dan artefak proteksi email (`[email protected]`).
   - Penambahan kolom pengenal unik `id` (`ID0001` s.d. `ID1185`).
3. **Dataset Evaluasi (`evaluation/pooling_kandidat_dinilai.csv`):** 315 pasangan kueri-dokumen hasil *top-k pooling* dari BM25 dan Dense Retrieval untuk **20 kueri uji** (10 kueri `Leksikal/Langsung` dan 10 kueri `Semantik/Awam`), masing-masing diberi label relevansi berjenjang:
   - `0` = Tidak Relevan (126 pasangan)
   - `1` = Cukup Relevan / Relevan Sebagian (121 pasangan)
   - `2` = Sangat Relevan (68 pasangan)

### Instruksi & Skrip Pengambilan Data Ulang (Opsional)
Jika ingin mengambil ulang artikel terbaru dari portal resmi `kemkes.go.id` dan menghasilkan korpus bersih dengan skema kolom yang identik (`id, sumber_portal, kata_kunci, judul, isi_artikel, url`):

1. Instal parser HTML tambahan (opsional, hanya dibutuhkan untuk *crawling* ulang):
   ```bash
   pip install beautifulsoup4
   ```
2. Jalankan skrip pengambilan & pembersihan berikut (contoh disimpan sebagai `collect_data.py`):
   ```python
   import re
   import time
   import requests
   import pandas as pd
   from bs4 import BeautifulSoup

   BASE_URL = "https://kemkes.go.id"
   KEYWORDS = [
       "asi eksklusif",
       "gizi",
       "stunting",
       "makanan bergizi",
       "nutrisi",
       "gizi seimbang",
       "anemia",
   ]
   HEADERS = {"User-Agent": "Mozilla/5.0 (Academic IR Project; Kemenkes Corpus Collector)"}

   def fetch_article(url: str) -> tuple[str, str]:
       resp = requests.get(url, headers=HEADERS, timeout=20)
       resp.raise_for_status()
       soup = BeautifulSoup(resp.text, "html.parser")
       title_el = soup.find("h1")
       title = title_el.get_text(" ", strip=True) if title_el else ""
       paragraphs = [p.get_text(" ", strip=True) for p in soup.select("article p, .content p, p")]
       # Hapus duplikasi paragraf berurutan dan artefak email
       seen, clean_paras = set(), []
       for p in paragraphs:
           p = re.sub(r"\[email\s+protected\]", "", p).strip()
           if len(p) > 30 and p not in seen:
               seen.add(p)
               clean_paras.append(p)
       body = re.sub(r"\s+", " ", " ".join(clean_paras)).strip()
       return title, body

   def clean_corpus(raw_csv: str, clean_csv: str):
       df = pd.read_csv(raw_csv)
       # Hapus duplikasi URL dan halaman non-artikel/PPID
       df = df.drop_duplicates(subset=["url"]).dropna(subset=["judul", "isi_artikel"])
       non_article_pattern = r"^(INFORMASI BERKALA|INFORMASI SETIAP SAAT|Infografis )"
       df = df[~df["judul"].str.contains(non_article_pattern, case=False, regex=True)]
       df = df[df["isi_artikel"].str.len() >= 300].copy()

       # Bersihkan artefak teks
       df["isi_artikel"] = (
           df["isi_artikel"]
           .astype(str)
           .str.replace(r"\[email\s+protected\]", "", regex=True)
           .str.replace(r"\s+", " ", regex=True)
           .str.strip()
       )
       df = df.reset_index(drop=True)
       df.insert(0, "id", [f"ID{i + 1:04d}" for i in range(len(df))])
       df.to_csv(clean_csv, index=False)
       print(f"Korpus bersih tersimpan di {clean_csv} ({len(df)} dokumen).")
   ```
3. Untuk membersihkan ulang korpus mentah yang sudah ada di repositori menjadi korpus bersih, cukup panggil fungsi `clean_corpus("korpus_1200_artikel_kemenkes.csv", "korpus_1200_artikel_kemenkes_clean.csv")`.

> **Catatan Reproduktibilitas:** Saat menjalankan crawling langsung, gunakan jeda permintaan (`time.sleep(1)`) untuk menghormati server tujuan. Untuk mereproduksi angka evaluasi pada laporan secara identik, gunakan file `korpus_1200_artikel_kemenkes_clean.csv` dan indeks di folder `models/` yang sudah dibekukan di repositori.

---

## Random Seed Tetap & Jaminan Reproduktibilitas

Agar proses pembangunan indeks maupun evaluasi dapat dijalankan ulang dengan hasil metrik yang **konsisten dan deterministik**, seluruh skrip pengindeksan dan evaluasi menetapkan **random seed tetap `SEED = 42`** melalui fungsi `set_seed(42)` pada [`src/indexer.py`](src/indexer.py), [`src/evaluate.py`](src/evaluate.py), dan [`eval.py`](eval.py):

```python
SEED = 42

def set_seed(seed: int = SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

Selain pengaturan seed global, determinisme hasil juga dijamin oleh desain algoritmik sistem:
- **BM25 (`BM25Okapi`):** Sepenuhnya deterministik dengan parameter tetap `k1=1.5` dan `b=0.75`.
- **FAISS (`faiss.IndexFlatIP`):** Menggunakan pencarian *exact inner product* (bukan *approximate nearest neighbor* berbasis sampling acak), sehingga urutan dokumen hasil pencarian identik pada setiap eksekusi.
- **Model Embedding:** Menggunakan checkpoint tetap `intfloat/multilingual-e5-base` pada mode inferensi (`eval()`).

---

## Cara Menjalankan Program

Pastikan virtual environment `.venv` sudah aktif sebelum menjalankan perintah di bawah ini.

### 1. (Opsional) Membangun Ulang Indeks BM25 & FAISS
File indeks siap pakai (`models/documents.pkl`, `models/bm25_index.pkl`, dan `models/faiss.index`) sudah tersedia di direktori `models/`. Jika ingin membangun ulang seluruh indeks dari awal menggunakan korpus bersih dengan `SEED = 42`:

```bash
python -m src.indexer --corpus korpus_1200_artikel_kemenkes_clean.csv --models-dir models --seed 42
```

### 2. Menjalankan Ulang Evaluasi Sistem IR
**Cara 1 — Menggunakan skrip evaluasi utama (`eval.py`, default `SEED = 42`):**
```bash
python eval.py
```

**Cara 2 — Menggunakan modul evaluasi terstruktur (`src/evaluate.py`) dengan argumen CLI:**
```bash
python -m src.evaluate --rated-csv evaluation/pooling_kandidat_dinilai.csv --models-dir models --seed 42
```

> **Tips Mode Offline:** Jika model `intfloat/multilingual-e5-base` sudah pernah diunduh ke cache Hugging Face lokal, evaluasi dapat dijalankan tanpa koneksi internet dengan menetapkan variabel lingkungan `HF_HUB_OFFLINE=1`:
> - Windows PowerShell: `$env:HF_HUB_OFFLINE="1"; python eval.py`
> - Linux / macOS: `HF_HUB_OFFLINE=1 python eval.py`

### 3. Menjalankan Aplikasi Web Pencarian (Streamlit)
```bash
streamlit run app.py
```

Setelah server berjalan, buka browser dan akses alamat yang ditampilkan di terminal (umumnya `http://localhost:8501`). Di antarmuka web, pengguna dapat:
- Memilih metode pencarian di sidebar: **Bandingkan Keduanya (Side-by-Side)**, **Dense Retrieval (Multilingual-E5)**, atau **Baseline Leksikal (BM25)**.
- Mengatur jumlah dokumen yang ditampilkan (**Top-K**: `3`–`10`).
- Mencoba kueri uji leksikal maupun bahasa awam, misalnya:
  - `pencegahan stunting pada balita`
  - `cara mencegah anak tumbuh pendek`
  - `cara menurunkan tekanan darah tinggi tanpa obat`

---

## Ringkasan Hasil Evaluasi (20 Kueri Uji, `SEED = 42`)

| Metode | nDCG@10 | MAP | MRR | P@5 | Latensi Rata-rata* | Ukuran Indeks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Leksikal)** | 0.6888 | 0.5499 | 0.8821 | 0.6600 | ~3.58 ms | 1.77 MB |
| **Dense Retrieval (Multilingual-E5)** | **0.7831** | **0.6363** | **0.9050** | **0.8000** | ~86.40 ms | 3.47 MB |

*\*Catatan: Skor relevansi (`nDCG@10`, `MAP`, `MRR`, `P@5`) dan ukuran indeks bersifat deterministik dan akan selalu sama saat dijalankan ulang pada korpus dan qrels yang sama dengan `SEED = 42`. Nilai latensi rata-rata (ms) dapat bervariasi bergantung spesifikasi perangkat keras (CPU/GPU) yang digunakan.*

---

## Disclaimer Medis

Informasi yang ditampilkan pada sistem ini bersumber dari artikel resmi Kementerian Kesehatan RI dan hanya ditujukan untuk keperluan edukasi serta informasi umum. Hasil pencarian **bukan pengganti diagnosis, saran, atau penanganan medis profesional**. Selalu konsultasikan kondisi kesehatan Anda dengan dokter atau tenaga kesehatan yang berkualifikasi.
