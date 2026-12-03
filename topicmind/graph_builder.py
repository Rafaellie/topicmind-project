"""
Modul Konstruksi Topic Graph (Tahap 3).

Tanggung jawab modul ini adalah membangun matriks kemunculan biner M berukuran
N x m, menghitung koefisien kemiripan Jaccard J(a,b) untuk setiap pasangan
tema, serta menyaring sisi yang lemah (edge pruning) berdasarkan ambang batas
tau. sesuai rancangan subbab 3.4 pada naskah.

Catatan rancangan (A3 / B4): keluaran modul ini HANYA memuat himpunan tema T
beserta sisi co-occurrence. Simpul akar (v_root) dan sisi hierarkis ditambahkan
oleh MindMapVisualizer pada Tahap 4 sehingga V = {v_root} UNION T.
"""

from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np


class GraphBuilder:
    """
    Modul pembangun Topic GraphTopicMind.

    Menghitung matriks kemunculan biner M, koefisien Jaccard J(a,b), dan
    melakukan penyaringan sisi (edge pruning) terhadap ambang batas tau.

    Atribut Utama:
        1) threshold (float): ambang tau untuk edge pruning.
        2) n_responses (int): jumlah respons N yang menjadi jumlah baris matriks M.
        3) graph (nx.Graph): graf tema hasil konstruksi.
    """

    def __init__(self, co_threshold: float = 0.15):
        """
        Args:
            co_threshold: Nilai ambang batas Jaccard Index (tau) untuk penyaringan sisi.
        """
        self.threshold = float(co_threshold)
        self.n_responses = 0
        self.graph: Optional[nx.Graph] = None
        self.node_ids: List[str] = []
        self.jaccard_matrix: Optional[np.ndarray] = None
        self.adjacency_matrix: Optional[np.ndarray] = None
        self.binary_matrix: Optional[np.ndarray] = None
        self.degrees: Optional[np.ndarray] = None
        self.isolated_themes: List[str] = []

    # ------------------------------------------------------------------ #
    # Metode Utama                                                       #
    # ------------------------------------------------------------------ #
    def build(self, themes: List[Dict[str, Any]], n_responses: int) -> nx.Graph:
        """
        Membangun matriks kemunculan biner M, menghitung Jaccard J(a,b),
        memangkas sisi dengan J(a,b) < tau, dan mengembalikan graf tema.

        Args:
            themes: Daftar tema hasil ekstraksi LLM (kamus JSON 'themes').
            n_responses: Jumlah respons N (jumlah baris matriks M).

        Returns:
            Objek nx.Graph tak berarah yang simpulnya adalah tema dan sisinya
            adalah relasi co-occurrence berbobot J.
        """
        themes = list(themes or [])
        self.n_responses = int(n_responses or 0)

        node_ids = [str(t.get("theme_id") or f"T{i + 1}") for i, t in enumerate(themes)]

        matrix = self.build_occurrence_matrix(themes)
        weights = self.compute_jaccard(matrix)
        adjacency = self.compute_adjacency(weights)
        binary = (adjacency > 0).astype(int)
        degrees = binary.sum(axis=1) if binary.size else np.zeros(0, dtype=int)
        isolated_idx = np.where(degrees == 0)[0] if degrees.size else np.zeros(0, dtype=int)
        isolated_themes = [node_ids[int(i)] for i in isolated_idx]

        self.node_ids = list(node_ids)
        self.jaccard_matrix = weights
        self.adjacency_matrix = adjacency
        self.binary_matrix = binary
        self.degrees = degrees
        self.isolated_themes = isolated_themes

        edges = self.prune_edges(weights)

        G = nx.Graph()
        G.graph["tau"] = self.threshold
        G.graph["n_responses"] = self.n_responses
        G.graph["n_themes"] = len(themes)
        G.graph["isolated_themes"] = isolated_themes

        # 1. Simpul Tema (himpunan T)
        for idx, t in enumerate(themes):
            assoc_ids = [int(x) for x in (t.get("associated_response_ids") or [])]
            G.add_node(
                node_ids[idx],
                label=str(t.get("theme_name") or node_ids[idx]),
                description=str(t.get("description") or ""),
                subthemes=list(t.get("subthemes") or []),
                response_count=len(assoc_ids),
                associated_response_ids=assoc_ids,
                node_type="theme",
                theme_index=idx,
            )

        # 2. Sisi Co-occurrence berbobot J (hanya yang J >= tau)
        for a, b, j_value in edges:
            G.add_edge(
                node_ids[a],
                node_ids[b],
                weight=round(float(j_value), 4),
                jaccard=round(float(j_value), 4),
                edge_type="cooccurrence",
            )

        # 3. Kumpulkan seluruh pasangan co-occurrence (termasuk yang di bawah tau)
        #    untuk kontrol slider dinamis dan rincian koneksi pada modal
        all_edges = []
        m = weights.shape[0] if weights.ndim == 2 else 0
        for a in range(m):
            for b in range(a + 1, m):
                j_value = float(weights[a, b])
                if j_value > 0.0:
                    co_count = int(np.sum((matrix[:, a] == 1) & (matrix[:, b] == 1))) if matrix.ndim == 2 else 0
                    all_edges.append((node_ids[a], node_ids[b], round(j_value, 4), co_count))

        G.graph["all_cooccurrence_edges"] = all_edges
        G.graph["total_cooccurrence_edges"] = len(all_edges)

        # Simpan relasi lengkap per simpul untuk jendela detail modal (Gambar 3.9)
        for idx_a, nid_a in enumerate(node_ids):
            conns = []
            for idx_b, nid_b in enumerate(node_ids):
                if idx_a == idx_b:
                    continue
                j_val = float(weights[idx_a, idx_b]) if weights.ndim == 2 else 0.0
                if j_val > 0.0:
                    co_cnt = int(np.sum((matrix[:, idx_a] == 1) & (matrix[:, idx_b] == 1))) if matrix.ndim == 2 else 0
                    conns.append({
                        "target": nid_b,
                        "target_name": str(themes[idx_b].get("theme_name") or nid_b),
                        "weight": round(j_val, 4),
                        "count": co_cnt,
                        "above_tau": j_val >= self.threshold,
                    })
            conns.sort(key=lambda x: x["weight"], reverse=True)
            G.nodes[nid_a]["all_connections"] = conns

        # 4. Metrik centrality untuk keperluan analisis lanjutan
        if G.number_of_nodes() > 1:
            degree_c = nx.degree_centrality(G)
            for n in G.nodes:
                G.nodes[n]["degree_centrality"] = degree_c.get(n, 0.0)

        self.graph = G
        return G

    def get_adjacency(self, include_root: bool = False) -> Dict[str, Any]:
        """
        Mengembalikan matriks keterkaitan (adjacency matrix) A, matriks biner B,
        derajat setiap simpul tema, serta daftar tema terisolasi (subbab 3.4.4).

        Args:
            include_root: Jika True, menambahkan simpul akar (ROOT) sebagai
                baris dan kolom ke-(m + 1) bernilai 1 pada seluruh sisi
                hierarkis (diagonal tetap 0).

        Returns:
            Dictionary berisi 'node_ids', 'matrix', 'binary_matrix',
            'degrees', 'isolated_themes', dan 'tau'.
        """
        if self.adjacency_matrix is None:
            raise ValueError(
                "Matriks keterkaitan belum dibangun. Panggil '.build()' terlebih dahulu!"
            )

        node_ids = list(self.node_ids)
        A = self.adjacency_matrix.copy()

        if include_root:
            m = len(node_ids)
            expanded = np.ones((m + 1, m + 1), dtype=float)
            expanded[:m, :m] = A
            expanded[m, m] = 0.0
            A = expanded
            node_ids.append("ROOT")

        B = (A > 0).astype(int)
        degrees = B.sum(axis=1) if B.size else np.zeros(0, dtype=int)

        return {
            "node_ids": node_ids,
            "matrix": np.round(A, 4).tolist(),
            "binary_matrix": B.tolist(),
            "degrees": {nid: int(deg) for nid, deg in zip(node_ids, degrees)},
            "isolated_themes": list(self.isolated_themes),
            "tau": self.threshold,
        }

    # ------------------------------------------------------------------ #
    # Metode Private                                                     #
    # ------------------------------------------------------------------ #
    def build_occurrence_matrix(self, themes: List[Dict[str, Any]]) -> np.ndarray:
        """
        Membangun matriks kemunculan biner M berukuran N x m dari
        associated_response_ids setiap tema.

        Args:
            themes: Daftar tema hasil ekstraksi LLM.

        Returns:
            numpy.ndarray bertipe int dengan.shape (N, m).
        """
        themes = list(themes or [])
        m = len(themes)

        raw_ids: List[List[int]] = []
        for t in themes:
            ids = []
            for x in (t.get("associated_response_ids") or []):
                try:
                    ids.append(int(x))
                except (TypeError, ValueError):
                    continue
            raw_ids.append(ids)

        n = self.n_responses
        if n <= 0:
            n = max((max(ids) + 1 for ids in raw_ids if ids), default=0)
        self.n_responses = n

        # Deteksi basis ID (0-based atau 1-based) agar pemetaan baris tetap
        # konsisten walaupun LLM mengembalikan penomoran dengan basis berbeda.
        base = self._detect_id_base(raw_ids, n)

        M = np.zeros((n, m), dtype=int)
        for j, ids in enumerate(raw_ids):
            for resp_id in ids:
                row = resp_id - base
                if 0 <= row < n:
                    M[row, j] = 1
        return M

    def compute_jaccard(self, matrix: np.ndarray) -> np.ndarray:
        """
        Menghitung matriks koefisien Jaccard J(a,b) berukuran m x m.

        Rumus: J(a,b) = n_ab / (n_a + n_b - n_ab)
        dengan n_a = jumlah respons memuat tema a, n_b = jumlah respons memuat
        tema b, dan n_ab = jumlah respons memuat kedua tema secara bersamaan.

        Args:
            matrix: Matriks kemunculan biner M berukuran N x m.

        Returns:
            numpy.ndarray berukuran m x m berisi nilai J pada rentang [0, 1].
        """
        matrix = np.asarray(matrix, dtype=float)
        if matrix.ndim != 2 or matrix.size == 0:
            return np.zeros((0, 0), dtype=float)

        n_a = matrix.sum(axis=0)                  # (m,) jumlah kemunculan tiap tema
        co = matrix.T @ matrix                   # (m, m) n_ab
        denom = n_a[:, None] + n_a[None, :] - co  # |Ra U Rb|
        J = np.divide(
            co,
            denom,
            out=np.zeros_like(co, dtype=float),
            where=denom > 0,
        )
        np.fill_diagonal(J, 0.0)
        return J

    def compute_adjacency(
        self,
        weights: np.ndarray,
        threshold: Optional[float] = None,
    ) -> np.ndarray:
        """
        Membentuk matriks keterkaitan (adjacency matrix) A berukuran m x m
        dari matriks Jaccard J setelah penyaringan sisi pada ambang tau.

        A(a, b) = J(a, b) jika a != b dan J(a, b) >= tau; 0 selainnya.

        Args:
            weights: Matriks Jaccard J berukuran m x m.
            threshold: Ambang batas tau (default: self.threshold).

        Returns:
            numpy.ndarray berukuran m x m berisi bobot sisi co-occurrence.
        """
        weights = np.asarray(weights, dtype=float)
        if weights.ndim != 2 or weights.size == 0:
            return np.zeros((0, 0), dtype=float)

        tau = self.threshold if threshold is None else float(threshold)
        A = np.where(weights >= tau, weights, 0.0)
        np.fill_diagonal(A, 0.0)
        return A

    def prune_edges(self, weights: np.ndarray) -> List[Tuple[int, int, float]]:
        """
        Memangkas sisi graf yang nilainya di bawah ambang batas tau.

        Args:
            weights: Matriks J(a,b) berukuran m x m.

        Returns:
            Daftar tuple (a, b, J) untuk pasangan tema dengan a < b dan J >= tau.
        """
        weights = np.asarray(weights, dtype=float)
        edges: List[Tuple[int, int, float]] = []
        if weights.ndim != 2:
            return edges

        m = weights.shape[0]
        for a in range(m):
            for b in range(a + 1, m):
                j_value = float(weights[a, b])
                if j_value >= self.threshold:
                    edges.append((a, b, j_value))
        return edges

    # ------------------------------------------------------------------ #
    # Helper                                                             #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _detect_id_base(raw_ids: List[List[int]], n: int) -> int:
        """
        Menentukan basis penomoran ID respons (0 atau 1) agar ID yang
        dikembalikan LLM tetap terpetakan ke baris matriks M.

        associated_response_ids adalah nomor urut global respons setelah
        pembersihan. Bila seluruh ID berada pada rentang 1..N, ID tersebut
        ditafsirkan sebagai 1-based; selain itu digunakan 0-based.
        """
        flat = [i for ids in raw_ids for i in ids]
        if not flat:
            return 0
        lo, hi = min(flat), max(flat)
        if lo >= 1 and hi <= n and n > 0:
            return 1
        return 0
