"""
Kelas pengontrol utama (facade/controller) TopicMind.

Kelas ini memfasilitasi interaksi pengguna dengan seluruh modul internal:
ingesti data survei, ekstraksi tematik berbasis LLM, konstruksi Topic Graph,
serta perenderan keluaran visualisasi. Antarmuka publiknya mengikuti Tabel 3.1
spesifikasi metode pada naskah.
"""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

import networkx as nx
import pandas as pd

from .graph_builder import GraphBuilder
from .insight_generator import InsightGenerator
from .llm_engine import LLMExtractionEngine
from .visualizer import MindMapVisualizer


class SurveyTopicMindMap:
    """
    Kelas pengontrol utama (high-level facade) TopicMind untuk ingesti data survei,
    ekstraksi tematik berbasis LLM, konstruksi Topic Graph, dan visualisasi interaktif.

    Atribut Utama:
        1) api_key (str): kunci otentikasi API.
        2) model_name (str): nama model LLM yang digunakan.
        3) co_threshold (float): ambang batas kemiripan Jaccard.
        4) responses (list): daftar respons yang sudah dibersihkan beserta indeks
           baris aslinya; menjadi sumber kutipan pada jendela modal.
        5) themes (dict): hasil ekstraksi tema.
        6) graph (nx.Graph): graf tema hasil build_graph().
        7) insights (dict | None): hasil wawasan tematik Tahap 4 (opsional).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-3.8-flash",
        co_threshold: float = 0.15,
        survey_title: str = "Hasil Analisis Survei",
        temperature: float = 0.0,
        batch_size: int = 50,
        max_retries: int = 3,
        merge_threshold: float = 0.80,
        embedding_model: str = "gemini-embedding-001",
        max_themes: Optional[int] = 9,
        min_support: Optional[int] = 2,
        seed: Optional[int] = 42,
        cache_dir: Optional[str] = None,
        min_themes: int = 3,
        target_themes: Optional[int] = None,
        merge_floor: Optional[float] = 0.70,
    ):
        """
        Menginisialisasi objek pustaka, konfigurasi API key, versi model LLM,
        dan nilai ambang batas kesamaan.

        Args:
            api_key: Gemini API Key (bila None, membaca dari environment variable
                GEMINI_API_KEY).
            model_name: Nama model Gemini untuk pembangkitan tema.
            co_threshold: Ambang batas kemiripan Jaccard (tau); sisi dengan
                J(a,b) < tau dipangkas.
            survey_title: Judul survei untuk simpul akar Mind Map.
            temperature: Parameter pembangkitan (generation).
            batch_size: Jumlah respons per batch.
            max_retries: Batas percobaan ulang pada galat jaringan atau HTTP 429.
            merge_threshold: Ambang kemiripan kosinus theta untuk penggabungan tema.
            embedding_model: Nama model embedding untuk penggabungan tema.
            max_themes: Batas atas jumlah tema akhir M (default: 9, termasuk
                "Lainnya"). Bila None, pembatasan tidak dijalankan.
            min_support: Jumlah respons minimum s_min agar tema berdiri sendiri
                (default: 2). Tema di bawah nilai ini dipindahkan ke "Lainnya".
            seed: Seed pembangkitan opsional untuk menekan variasi antar-eksekusi
                (default: 42; set None untuk menonaktifkan).
            cache_dir: Folder cache jawaban LLM/embedding agar eksekusi ulang
                dengan masukan dan parameter sama menghasilkan keluaran identik.
            min_themes: Batas bawah jumlah node akhir (3..20, default 3).
            target_themes: Bila diisi (3..20), pengguna memilih jumlah node
                akhir termasuk "Lainnya"; None = mode otomatis menurut data.
            merge_floor: Mode otomatis: pasangan tema dengan kemiripan kosinus
                >= nilai ini digabung (default 0,70; None menonaktifkan).
        """
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model_name = model_name
        self.co_threshold = float(co_threshold)
        self.survey_title = survey_title
        self.max_themes = max_themes
        self.min_support = min_support
        self.seed = int(seed) if seed is not None else None

        self.llm_engine = LLMExtractionEngine(
            api_key=self.api_key,
            model_name=model_name,
            embedding_model=embedding_model,
            temperature=temperature,
            batch_size=batch_size,
            max_retries=max_retries,
            merge_threshold=merge_threshold,
            max_themes=max_themes,
            min_support=min_support,
            seed=self.seed,
            cache_dir=cache_dir,
            min_themes=min_themes,
            target_themes=target_themes,
            merge_floor=merge_floor,
        )
        self.graph_builder = GraphBuilder(co_threshold=self.co_threshold)
        self.visualizer = MindMapVisualizer()
        self.insight_generator = InsightGenerator(
            api_key=self.api_key,
            model_name=model_name,
            temperature=temperature,
            max_retries=max_retries,
            seed=self.seed,
        )

        self.responses: List[Dict[str, Any]] = []
        self.themes: Dict[str, Any] = {}
        self.graph: Optional[nx.Graph] = None
        self.insights: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ #
    # Metode Utama                                                       #
    # ------------------------------------------------------------------ #
    def fit_transform(
        self,
        data: Union[pd.DataFrame, List[str], str],
        text_column: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Menjalankan seluruh alur pipa pemrosesan: membersihkan data teks,
        mengeksekusi ekstraksi tematik berbasis LLM secara bertahap, dan
        mengembalikan hasil terstruktur JSON.

        Args:
            data: Pandas DataFrame, list of string, atau path berkas CSV.
            text_column: Nama kolom teks. Wajib untuk DataFrame dan berkas CSV,
                diabaikan untuk list teks.

        Returns:
            Dictionary terstruktur hasil ekstraksi tematik ('themes').
        """
        self.responses = self._prepare_responses(data, text_column)

        print(
            f"[1/3] Memproses {len(self.responses)} baris respons survei "
            f"ke Gemini API (model: {self.model_name})..."
        )
        self.themes = self.llm_engine.extract_themes(
            [r["text"] for r in self.responses]
        )

        print("[2/3] Membangun Topic Graph & Matriks Co-occurrence (Jaccard Similarity Index)...")
        self.build_graph()

        print("[3/3] Selesai!")
        return self.themes

    def build_graph(self, co_threshold: Optional[float] = None) -> nx.Graph:
        """
        Membangun matriks kemunculan bersama (co-occurrence), menghitung Jaccard
        Index, menyaring sisi (pruning), dan mengembalikan objek graf NetworkX.

        Args:
            co_threshold: Opsional, nilai ambang batas Jaccard (tau) baru
                untuk membangun ulang graf tanpa memanggil ulang LLM.

        Returns:
            Objek nx.Graph (graf tema, tanpa simpul akar).
        """
        if not self.themes:
            raise ValueError("Data tematik belum diekstrak. Panggil '.fit_transform()' terlebih dahulu!")

        if co_threshold is not None:
            self.co_threshold = float(co_threshold)
            self.graph_builder.threshold = self.co_threshold

        self.graph = self.graph_builder.build(
            themes=self.themes.get("themes", []),
            n_responses=len(self.responses),
        )
        self.graph.graph["title"] = self.survey_title
        return self.graph

    def get_extraction_report(self) -> Dict[str, Any]:
        """
        Ringkasan ekstraksi terakhir: mode, cakupan oleh LLM (coverage_llm_pct),
        jumlah respons di "Lainnya", jumlah penggabungan, kemiripan tertinggi
        antar-tema akhir, dan peringatan.
        """
        return dict(self.llm_engine.report)

    def get_themes(self) -> Dict[str, Any]:
        """
        Mengembalikan hasil ekstraksi tema.

        Returns:
            Dictionary {'themes': [...]} beserta metadata eksekusi.
        """
        if not self.themes:
            raise ValueError(
                "Hasil ekstraksi tema belum tersedia. Panggil '.fit_transform()' terlebih dahulu!"
            )
        return self.themes

    def get_graph(self) -> nx.Graph:
        """
        Mengembalikan graf tema hasil build_graph().

        Returns:
            Objek nx.Graph.
        """
        if self.graph is None:
            raise ValueError(
                "Graf belum dibangun. Panggil '.fit_transform()' atau '.build_graph()' terlebih dahulu!"
            )
        return self.graph

    def get_adjacency(self, include_root: bool = False) -> Dict[str, Any]:
        """
        Mengembalikan matriks keterkaitan (adjacency matrix) A antar-tema,
        matriks biner B, derajat node, serta daftar tema terisolasi.

        Args:
            include_root: Jika True, menambahkan simpul akar (ROOT) sebagai
                baris dan kolom ke-(m + 1) bernilai 1 pada seluruh sisi
                hierarkis.

        Returns:
            Dictionary berisi 'node_ids', 'matrix', 'binary_matrix',
            'degrees', 'isolated_themes', dan 'tau'.
        """
        if self.graph is None:
            raise ValueError(
                "Graf belum dibangun. Panggil '.fit_transform()' atau '.build_graph()' terlebih dahulu!"
            )
        return self.graph_builder.get_adjacency(include_root=include_root)

    def generate_insights(self) -> Optional[Dict[str, Any]]:
        """
        Menghasilkan wawasan tematik Tahap 4 (AI Insight Generator, opsional).

        Mengekstrak fakta graf secara deterministik, menyusun prompt kedua,
        memanggil Gemini API, dan memvalidasi skema serta kecocokan angka
        dengan fakta graf. Bila validasi gagal terus-menerus, mengembalikan
        None (fallback) sehingga Tahap 5 tetap dapat dijalankan tanpa panel
        wawasan.

        Returns:
            Dictionary wawasan atau None bila generator tidak tersedia /
            gagal setelah percobaan ulang.
        """
        if self.graph is None:
            self.build_graph()
        self.insights = self.insight_generator.generate(
            graph=self.graph,
            themes_data=self.themes,
            responses=self.responses,
            tau=self.co_threshold,
        )
        return self.insights

    def get_insights(self) -> Optional[Dict[str, Any]]:
        """
        Mengembalikan hasil wawasan tematik Tahap 4.

        Bila wawasan belum pernah dihasilkan, mencoba menghasilkannya sekarang
        (best-effort; gagal diam-diam dan mengembalikan None).

        Returns:
            Dictionary wawasan atau None.
        """
        if self.insights is None:
            try:
                self.generate_insights()
            except Exception:  # pragma: no cover - fallback aman
                self.insights = None
        return self.insights

    def to_json(self, output_filepath: str = "topicmind_result.json") -> str:
        """
        Menyimpan tema, relasi co-occurrence, dan wawasan ke berkas JSON.

        Berkas memuat kunci 'themes' (hasil ekstraksi), 'edges' (relasi
        co-occurrence beserta bobot J), 'insights' (wawasan tematik Tahap 4,
        opsional), dan 'metadata' (nama model, nilai parameter, dan tanggal
        eksekusi) sehingga hasil dapat direproduksi.

        Args:
            output_filepath: Path berkas JSON keluaran.

        Returns:
            Path absolut berkas JSON yang disimpan.
        """
        themes = self.get_themes()
        graph = self.get_graph()

        edges = [
            {
                "source": str(u),
                "target": str(v),
                "weight": float(data.get("weight", 0.0)),
            }
            for u, v, data in graph.edges(data=True)
            if data.get("edge_type", "cooccurrence") == "cooccurrence"
        ]

        payload = {
            "themes": themes.get("themes", []),
            "edges": edges,
            "adjacency_matrix": self.get_adjacency(),
            "insights": self.insights,
            "metadata": {
                "library": "TopicMind",
                "version": _package_version(),
                "model_name": self.model_name,
                "actual_models_used": list(self.llm_engine.used_models),
                "embedding_model": self.llm_engine.embedding_model,
                "actual_embedding_model_used": self.llm_engine.used_embedding_model,
                "insight_model_used": self.insight_generator.last_used_model,
                "co_threshold": self.co_threshold,
                "merge_threshold": self.llm_engine.merge_threshold,
                "max_themes": self.llm_engine.max_themes,
                "min_support": self.llm_engine.min_support,
                "min_themes": self.llm_engine.min_themes,
                "target_themes": self.llm_engine.target_themes,
                "merge_floor": self.llm_engine.merge_floor,
                "extraction_report": self.get_extraction_report(),
                "temperature": self.llm_engine.temperature,
                "seed": self.seed,
                "cache_dir": self.llm_engine.cache_dir,
                "batch_size": self.llm_engine.batch_size,
                "max_retries": self.llm_engine.max_retries,
                "n_responses": len(self.responses),
                "n_themes": len(themes.get("themes", [])),
                "n_edges": len(edges),
                "survey_title": self.survey_title,
                "executed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
        }

        with open(output_filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        return os.path.abspath(output_filepath)

    def generate_html(
        self,
        output_filepath: str = "mindmap_output.html",
        title: Optional[str] = None,
    ) -> str:
        """
        Merender graf menjadi berkas HTML interaktif mandiri yang dilengkapi
        panel kendali slider ambang tau dan jendela modal kutipan.

        Args:
            output_filepath: Path file HTML keluaran.
            title: Judul simpul akar (default: judul survei pada __init__).

        Returns:
            Path file HTML yang berhasil disimpan.
        """
        if self.graph is None:
            self.build_graph()

        if self.insights is None:
            try:
                self.generate_insights()
            except Exception:  # pragma: no cover - fallback aman
                self.insights = None

        return self.visualizer.render(
            graph=self.graph,
            themes=self.themes,
            responses=self.responses,
            output_filepath=output_filepath,
            notebook=False,
            title=title or self.survey_title,
            tau=self.co_threshold,
            meta=self._meta(),
            insights=self.insights,
        )

    def show_inline(
        self,
        output_filepath: str = "mindmap_output.html",
        height: Optional[str] = None,
        title: Optional[str] = None,
    ):
        """
        Menampilkan visualisasi Mind Map secara langsung (inline rendering) di
        dalam sel Jupyter Notebook atau Google Colab.

        Args:
            output_filepath: Path berkas HTML perenderan.
            height: Tinggi tampilan canvas di dalam sel notebook.
            title: Judul simpul akar.

        Returns:
            Objek IPython.display.HTML.
        """
        if self.graph is None:
            self.build_graph()

        if self.insights is None:
            try:
                self.generate_insights()
            except Exception:  # pragma: no cover - fallback aman
                self.insights = None

        return self.visualizer.show_inline(
            graph=self.graph,
            themes=self.themes,
            responses=self.responses,
            output_filepath=output_filepath,
            height=height,
            title=title or self.survey_title,
            tau=self.co_threshold,
            meta=self._meta(),
            insights=self.insights,
        )

    # ------------------------------------------------------------------ #
    # Helper                                                             #
    # ------------------------------------------------------------------ #
    def _prepare_responses(
        self,
        data: Union[pd.DataFrame, List[str], str],
        text_column: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Memvalidasi kolom teks, menghapus nilai kosong, menormalisasi spasi,
        dan menyimpan indeks baris asli setiap respons.
        """
        rows: List[Any] = []
        indices: List[int] = []

        if isinstance(data, pd.DataFrame):
            if text_column is None:
                raise ValueError(
                    "Harap tentukan parameter 'text_column' saat memasukkan pandas DataFrame."
                )
            if text_column not in data.columns:
                raise ValueError(
                    f"Kolom '{text_column}' tidak ditemukan pada DataFrame. "
                    f"Kolom tersedia: {list(data.columns)}"
                )
            series = data[text_column]
            for idx, value in series.items():
                if value is None or (isinstance(value, float) and pd.isna(value)):
                    continue
                rows.append(value)
                indices.append(int(idx) if isinstance(idx, (int,)) else len(indices))

        elif isinstance(data, str):
            # Path berkas CSV
            if not os.path.exists(data):
                raise FileNotFoundError(f"Berkas CSV tidak ditemukan: {data}")
            frame = pd.read_csv(data)
            if text_column is None:
                raise ValueError(
                    "Harap tentukan parameter 'text_column' saat memasukkan berkas CSV."
                )
            if text_column not in frame.columns:
                raise ValueError(
                    f"Kolom '{text_column}' tidak ditemukan pada berkas CSV. "
                    f"Kolom tersedia: {list(frame.columns)}"
                )
            series = frame[text_column]
            for idx, value in series.items():
                if value is None or (isinstance(value, float) and pd.isna(value)):
                    continue
                rows.append(value)
                indices.append(int(idx) if isinstance(idx, (int,)) else len(indices))

        elif isinstance(data, (list, tuple)):
            for position, value in enumerate(data):
                if value is None:
                    continue
                rows.append(value)
                indices.append(position)

        else:
            raise TypeError(
                "Data harus berupa pandas.DataFrame, list of string, atau path berkas CSV."
            )

        prepared: List[Dict[str, Any]] = []
        for resp_id, (raw, row_index) in enumerate(zip(rows, indices)):
            text = " ".join(str(raw).split())  # normalisasi spasi berlebih
            if not text:
                continue
            prepared.append({"id": resp_id, "row_index": row_index, "text": text})

        if not prepared:
            raise ValueError("Tidak ditemukan respons teks yang valid pada data masukan.")

        return prepared

    def _meta(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "co_threshold": self.co_threshold,
            "executed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }


def _package_version() -> str:
    try:
        from . import __version__

        return __version__
    except Exception:  # pragma: no cover
        return "0.1.0"
