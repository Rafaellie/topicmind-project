"""
Demo TopicMind pada dataset sekunder: Customer Support Feedback.

Jalankan:
    python run_customer_support.py

Kunci API dibaca dari environment variable GEMINI_API_KEY.
"""

import json
import os

import pandas as pd

from topicmind import SurveyTopicMindMap


DEFAULT_DATASET = r"d:\Kuliah\Dataset\Customer_support_data.csv\Customer_support_data.csv"
FALLBACK_DATASETS = [
    DEFAULT_DATASET,
    "Customer_support_data.csv",
    "Customer_support_sample.csv",
]


def resolve_dataset() -> str | None:
    """Mencari berkas dataset pada lokasi yang mungkin dipakai."""
    for path in FALLBACK_DATASETS:
        if os.path.exists(path):
            return path
    return None


def main():
    print("=" * 70)
    print("  TopicMind - Demo Analisis Dataset Sekunder (Customer Support Feedback) ")
    print("=" * 70)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("[-] GEMINI_API_KEY belum diatur.")
        print("    Jalankan: setx GEMINI_API_KEY \"<kunci-anda>\"  (PowerShell)")
        return

    dataset_path = resolve_dataset()
    if dataset_path is None:
        print(f"[-] Berkas dataset tidak ditemukan. Lokasi yang diperiksa: {FALLBACK_DATASETS}")
        return

    print(f"\n[1] Membaca dataset dari: {dataset_path}...")
    df = pd.read_csv(dataset_path, usecols=["Customer Remarks"], nrows=2500)

    # Menyaring baris yang memiliki Customer Remarks valid dan bermakna (> 15 karakter)
    df_clean = df.dropna(subset=["Customer Remarks"]).copy()
    df_clean = df_clean[df_clean["Customer Remarks"].str.strip().str.len() > 15]

    # Mengambil sampel representatif 30 respons untuk analisis tematik
    sample_size = min(30, len(df_clean))
    df_sample = df_clean.sample(n=sample_size, random_state=42).reset_index(drop=True)
    print(f"[+] Berhasil mengambil sampel {len(df_sample)} ulasan pelanggan terbuka.")

    print("\n[2] Inisialisasi SurveyTopicMindMap...")
    mindmap = SurveyTopicMindMap(
        api_key=api_key,
        model_name="gemini-3.8-flash",
        co_threshold=0.15,
        survey_title="Customer Support Feedback Analysis",
    )

    print("\n[3] Menjalankan alur ekstraksi tematik Gemini API & konstruksi graf...")
    results = mindmap.fit_transform(df_sample, text_column="Customer Remarks")

    print("\n[+] Hasil Ekstraksi Tema Utama (Qualitative Thematic Coding):")
    for t in results.get("themes", []):
        subthemes_str = ", ".join(t.get("subthemes", []))
        resp_count = len(t.get("associated_response_ids", []))
        print(f"  - [{t.get('theme_id')}] {t.get('theme_name')} ({resp_count} respons)")
        print(f"    Sub-tema   : {subthemes_str}")
        print(f"    Deskripsi  : {t.get('description')}")
        print()

    # Statistik Jaringan Graf
    graph = mindmap.get_graph()
    if graph:
        co_edges = [
            (u, v, d["weight"])
            for u, v, d in graph.edges(data=True)
            if d.get("edge_type") == "cooccurrence"
        ]
        print("[+] Statistik Topic Graph (NetworkX):")
        print(f"  - Total Simpul (Nodes): {graph.number_of_nodes()}")
        print(f"  - Total Sisi (Edges) : {graph.number_of_edges()}")
        print(f"  - Hubungan Co-occurrence (tau >= {mindmap.co_threshold}): {len(co_edges)} relasi")
        for u, v, w in co_edges:
            t1_name = graph.nodes[u].get("label", u)
            t2_name = graph.nodes[v].get("label", v)
            print(f"    * {u} ({t1_name[:25]}) <---> {v} ({t2_name[:25]}) | Jaccard = {w:.3f}")
        print()

    json_path = mindmap.to_json("topicmind_customer_support.json")
    print(f"[+] JSON terstruktur disimpan di: {json_path}")

    print("[4] Mengekspor visualisasi Mind Map interaktif...")
    output_html = mindmap.generate_html(output_filepath="mindmap_customer_support.html")
    print(f"\n[+] Visualisasi berhasil disimpan di:\n    {output_html}")
    print("[+] Silakan buka berkas tersebut di peramban web (browser) untuk melihat Mind Map interaktif!")


if __name__ == "__main__":
    main()
