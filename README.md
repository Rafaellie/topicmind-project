# TopicMind

**TopicMind** adalah pustaka Python modern untuk mengekstraksi topik survei menggunakan **Google Gemini LLM**, mengonstruksi graf Kemunculan Bersama (*co-occurrence network*) berbasis Jaccard Similarity Index menggunakan **NetworkX**, dan menyajikan visualisasi peta pikiran (*mindmap*) interaktif berbasis **Pyvis** & HTML Renderer.

Proyek ini dikembangkan berdasarkan spesifikasi dan rancangan arsitektur penelitian tugas akhir (NRP: 2372043, Universitas Kristen Maranatha).

---

## 📁 Struktur Proyek

```text
topicmind-project/
├── topicmind/                  # Folder package utama
│   ├── __init__.py             # Inisialisasi package & ekspor kelas
│   ├── core.py                 # Class utama (SurveyTopicMindMap - Facade)
│   ├── llm_engine.py           # Modul integrasi Gemini API & Prompting
│   ├── graph_builder.py        # Modul Co-occurrence, Jaccard Index & NetworkX
│   └── visualizer.py           # Modul Pyvis, Dynamic Slider, & Quote Modal
├── run_demo.py                 # Script demo mandiri (Survei Kampus - Kasus Primer)
├── run_customer_support.py     # Script uji benchmark (Customer Support - Kasus Sekunder)
├── TopicMind_Demo.ipynb        # Jupyter Notebook interaktif (show_inline)
├── pyproject.toml              # Konfigurasi instalasi pip (PEP 517/518)
└── README.md                   # Dokumentasi penggunaan
```

---

## 🚀 Instalasi

Instal package dalam mode editable (*development mode*):

```bash
pip install -e .
```

Atau instalasi standar:

```bash
pip install .
```

---

## 🔑 Konfigurasi API Key

Setel environment variable `GEMINI_API_KEY` dengan API Key dari Google AI Studio:

**Windows (PowerShell):**
```powershell
$env:GEMINI_API_KEY="your-gemini-api-key"
```

**Linux / macOS:**
```bash
export GEMINI_API_KEY="your-gemini-api-key"
```

---

## 💡 Cara Penggunaan

### 1. Menggunakan Script Demo Bawaan

- **Studi Kasus Data Primer (Survei Persepsi Kampus):**
  ```bash
  py run_demo.py
  ```
  *Menghasilkan:* `mindmap_output.html`

- **Studi Kasus Data Sekunder (Customer Support Feedback Dataset):**
  ```bash
  py run_customer_support.py
  ```
  *Menghasilkan:* `mindmap_customer_support.html`

- **Jupyter Notebook & Google Colab:**
  Buka atau upload `TopicMind_Demo.ipynb` di Google Colab / Jupyter Lab untuk menjalankan visualisasi secara *inline* di dalam sel notebook (`mindmap.show_inline()`).

---

### 2. Menjalankan di Google Colab

Untuk menjalankan visualisasi otomatis Mind Map di **Google Colab**:
1. Buka [Google Colab](https://colab.research.google.com/) dan upload file [`TopicMind_Demo.ipynb`](TopicMind_Demo.ipynb).
2. Install dependensi pada sel pertama:
   ```python
   !pip install -q google-genai pandas networkx pyvis
   ```
3. Setel API Key Gemini (bisa melalui fitur *Colab Secrets* atau environment variable):
   ```python
   import os
   os.environ["GEMINI_API_KEY"] = "your-gemini-api-key"
   ```
4. Jalankan analisis tematik dan panggil `mindmap.show_inline()`:
   ```python
   # Visualisasi interaktif akan langsung muncul di dalam sel Colab!
   mindmap.show_inline(height="720px")
   ```
5. Unduh file HTML mandiri ke komputer lokal langsung dari Colab (opsional):
   ```python
   from google.colab import files
   files.download("mindmap_output.html")
   ```

---

### 2. Penggunaan Mandiri di Kode Python

```python
import pandas as pd
from topicmind import SurveyTopicMindMap

# 1. Contoh data tanggapan survei
df = pd.DataFrame({
    "jawaban_survei": [
        "Fasilitas laboratorium komputer sangat memuaskan, namun koneksi internet perlu ditingkatkan.",
        "Jadwal kuliah sering bertabrakan dan ruang kelas terasa terlalu panas.",
        "Dosen pengajar sangat ramah dan materi pembelajaran mudah dipahami.",
        "Sistem perpustakaan online sudah bagus tetapi koleksi buku fisik perlu diperbarui.",
        "Koneksi WiFi di area perpustakaan sering terputus saat jam sibuk."
    ]
})

# 2. Inisialisasi orchestrator TopicMind
#    co_threshold: batas ambang Jaccard Index (\tau), default 0.15
mindmap = SurveyTopicMindMap(co_threshold=0.15)

# 3. Proses tanggapan survei (Ekstraksi LLM + Topic Graph)
results = mindmap.fit_transform(df, text_column="jawaban_survei")

# 4. Ekspor visualisasi ke file HTML interaktif mandiri
output_html = mindmap.generate_html(output_filepath="survey_topicmap.html")
print(f"Visualisasi berhasil disimpan di: {output_html}")

# 5. Tampilkan langsung di sel Jupyter Notebook (opsional)
# mindmap.show_inline()
```

---

## 🛠 Modul & Komponen Berdasarkan Paper

1. **`SurveyTopicMindMap` (`core.py`)**: Interface tingkat tinggi (*facade*) yang mengorkestrasikan alur `fit_transform()`, `build_graph()`, `generate_html()`, dan `show_inline()`.
2. **`LLMEngine` / `LLMExtractionEngine` (`llm_engine.py`)**:
   - Memanfaatkan Gemini API (`gemini-2.5-flash` / `gemini-3.8-flash`).
   - *Structured Output JSON*: Mengekstrak 5–10 tema utama, deskripsi konteks, sub-tema, dan pemetaan indeks respons (`associated_response_ids`).
   - Dilengkapi mekanisme *batching*, *exponential backoff retry*, serta validasi skema JSON.
3. **`GraphBuilder` (`graph_builder.py`)**:
   - Mengonstruksi jaringan *Topic Graph* menggunakan `NetworkX`.
   - Menambahkan simpul akar (`ROOT`) sebagai pusat Mind Map.
   - Menghitung bobot kemunculan bersama menggunakan *Jaccard Similarity Index*:
     $$J_{a,b} = \frac{|A \cap B|}{|A \cup B|}$$
   - Menerapkan penyaringan sisi (*edge pruning*) berdasarkan $\tau \ge 0.15$ dan mengelola simpul terisolasi agar tetap terhubung ke akar.
4. **`MindMapVisualizer` (`visualizer.py`)**:
   - Merender visualisasi graf berbasis simulasi fisika *Force-Directed Layout* (Barnes-Hut) via `Pyvis`.
   - **Bilah Geser Ambang Batas Real-Time (*Dynamic Edge Weight Slider*)**: Slider di halaman HTML untuk menyaring visibilitas sisi graf secara interaktif tanpa reload.
   - **Jendela Modal Detail Kutipan (*Detail Modal Pop-up*)**: Klik simpul tema untuk melihat deskripsi, sub-tema, dan **bukti kutipan teks asli respons survei** guna mencegah risiko halusinasi visual.

---

## 📄 Lisensi

[MIT License](LICENSE)
