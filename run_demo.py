"""
Demo TopicMind: ekstraksi tematik dan visualisasi Mind Map otomatis.

Jalankan:
    python run_demo.py

Kunci API dibaca dari environment variable GEMINI_API_KEY (lihatBagian Privasi
pada subbab 3.1.4: kunci API dikelola melalui variabel lingkungan dan tidak
perlu ditulis ke berkas keluaran).
"""

import json
import os

import pandas as pd

from topicmind import SurveyTopicMindMap


SURVEY_DATA = [
    "Fasilitas laboratorium komputer sangat memuaskan, namun koneksi internet di gedung B perlu ditingkatkan.",
    "Jadwal kuliah sering bertabrakan dan AC ruang kelas terasa terlalu panas saat siang hari.",
    "Dosen pengajar sangat ramah, menguasai materi, dan penjelasan pembelajaran mudah dipahami.",
    "Sistem perpustakaan online sudah bagus tetapi koleksi buku fisik di perpustakaan utama perlu diperbarui.",
    "Koneksi WiFi di area perpustakaan sering terputus saat jam sibuk perkuliahan.",
    "Materi kuliah AI sangat relevan dengan kebutuhan industri saat ini.",
    "Pelayanan staf administrasi akademik cukup cepat dan responsif membantu mahasiswa.",
    "Kantin kampus menyediakan makanan higienis namun variasi menu perlu ditambah.",
    "Fasilitas ruang olahraga dan kebersihan kamar mandi kampus perlu diperbaiki secara rutin.",
    "Modul praktikum dan petunjuk laboratorium sangat jelas dan membantu pemahaman teori.",
]


def main():
    print("=" * 66)
    print("     TopicMind - Demo Ekstraksi Tematik & Mind Map Otomatis")
    print("=" * 66)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("[-] GEMINI_API_KEY belum diatur.")
        print("    Jalankan: setx GEMINI_API_KEY \"<kunci-anda>\"  (PowerShell)")
        return

    df = pd.DataFrame({"jawaban_survei": SURVEY_DATA})
    print(f"\n[+] Memproses {len(df)} tanggapan survei sampel...")

    # 1. Inisialisasi SurveyTopicMindMap
    mindmap = SurveyTopicMindMap(
        api_key=api_key,
        model_name="gemini-3.8-flash",
        co_threshold=0.15,
        survey_title="Evaluasi Fasilitas & Perkuliahan Kampus",
    )

    # 2. Jalankan fit_transform
    results = mindmap.fit_transform(df, text_column="jawaban_survei")

    print("\n[+] Hasil Ekstraksi Tema Utama (JSON):")
    print(json.dumps(results, indent=2, ensure_ascii=False))

    # 3. Akses data hasil terstruktur (get_themes / get_graph / to_json)
    themes = mindmap.get_themes()
    graph = mindmap.get_graph()
    print(f"\n[+] get_themes() -> {len(themes.get('themes', []))} tema")
    print(f"[+] get_graph()  -> {graph.number_of_nodes()} simpul, {graph.number_of_edges()} sisi")

    json_path = mindmap.to_json("topicmind_result.json")
    print(f"[+] to_json()    -> {json_path}")

    # 4. Ekspor ke HTML interaktif
    output_html = mindmap.generate_html(output_filepath="mindmap_output.html")
    print(f"\n[+] Visualisasi Mind Map berhasil disimpan di:\n    {output_html}")
    print("[+] Buka berkas HTML tersebut di peramban web (browser) Anda untuk mengeksplorasi Mind Map!")


if __name__ == "__main__":
    main()
