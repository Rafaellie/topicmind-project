"""
Modul Ekstraksi Tematik Berbasis LLM (Tahap 2).

Modul ini menangani pembagian data respons menjadi batch, penyusunan prompt
terstruktur, pemanggilan Gemini API, validasi skema JSON, penanganan galat
dengan exponential backoff, serta penggabungan tema lintas batch berdasarkan
kemiripan kosinus embedding (Algoritma 3.1).

Pustaka eksternal: Gemini API (google-genai).
"""

import hashlib
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from google import genai
    from google.genai import types

    HAS_GENAI = True
except ImportError:  # pragma: no cover - dependensi opsional saat offline
    genai = None
    types = None
    HAS_GENAI = False


# Kunci wajib pada skema JSON keluaran ekstraksi tema (lihat Tabel Skema JSON).
REQUIRED_KEYS = (
    "theme_id",
    "theme_name",
    "description",
    "subthemes",
    "associated_response_ids",
)

# Rentang jumlah tema utama per batch (5-9 tema, mengacu pada kapasitas memori
# kerja manusia sekitar tujuh (+/-2) butir informasi).
MIN_THEMES = 5
MAX_THEMES = 9


class LLMExtractionEngine:
    """
    Modul ekstraksi tematik berbasis Large Language Model.

    Atribut Utama:
        1) api_key (str) dan model_name (str): kunci dan nama model Gemini untuk
           pembangkitan tema.
        2) embedding_model (str): nama model embedding untuk penggabungan tema
           lintas batch.
        3) temperature (float): parameter pembangkitan, bernilai 0,2.
        4) batch_size (int): jumlah respons per batch.
        5) max_retries (int): batas percobaan ulang pada galat jaringan atau HTTP 429.
        6) merge_threshold (float): ambang kemiripan kosinus theta untuk
           penggabungan tema lintas batch.
    """

    #: Rantai model cadangan bila model utama tidak tersedia / sedang sibuk.
    MODEL_FALLBACKS = (
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-flash-latest",
    )

    EMBEDDING_FALLBACKS = (
        "gemini-embedding-001",
        "gemini-embedding-2",
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-3.8-flash",
        embedding_model: str = "gemini-embedding-001",
        temperature: float = 0.0,
        batch_size: int = 50,
        max_retries: int = 3,
        merge_threshold: float = 0.80,
        max_themes: Optional[int] = MAX_THEMES,
        min_support: Optional[int] = 2,
        seed: Optional[int] = 42,
    ):
        """
        Args:
            api_key: Gemini API Key. Jika None, membaca dari environment variable
                GEMINI_API_KEY.
            model_name: Nama model Gemini untuk pembangkitan tema.
            embedding_model: Nama model embedding untuk penggabungan tema.
            temperature: Parameter pembangkitan (generation). Nilai rendah untuk
                menekan variasi keluaran antar-eksekusi.
            batch_size: Jumlah respons per batch.
            max_retries: Batas percobaan ulang (exponential backoff 2s, 4s, 8s).
            merge_threshold: Ambang kemiripan kosinus theta (0..1) untuk
                penggabungan tema lintas batch.
            max_themes: Batas atas jumlah tema akhir M (termasuk "Lainnya").
                Bila None, pembatasan jumlah tema tidak dijalankan.
            min_support: Jumlah respons minimum s_min agar tema berdiri sendiri;
                tema di bawah nilai ini dipindahkan ke "Lainnya". Bila None,
                penyaringan dukungan minimum tidak dijalankan.
            seed: Seed pembangkitan opsional untuk menekan variasi keluaran LLM
                antar-eksekusi (default: 42; set None untuk menonaktifkan).
        """
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model_name = model_name
        self.embedding_model = embedding_model
        self.temperature = float(temperature)
        self.batch_size = int(batch_size)
        self.max_retries = int(max_retries)
        self.merge_threshold = float(merge_threshold)
        self.max_themes = int(max_themes) if max_themes is not None else None
        self.min_support = int(min_support) if min_support is not None else None
        self.seed = int(seed) if seed is not None else None
        self.used_models: List[str] = []
        self.used_embedding_model: Optional[str] = None

        if self.max_themes is not None and self.max_themes < 1:
            raise ValueError("Parameter 'max_themes' (M) harus bernilai >= 1 atau None.")
        if self.min_support is not None and self.min_support < 1:
            raise ValueError("Parameter 'min_support' (s_min) harus bernilai >= 1 atau None.")

        self.client = None
        if self.api_key and HAS_GENAI:
            self.client = genai.Client(api_key=self.api_key)

    # ------------------------------------------------------------------ #
    # Metode Utama                                                       #
    # ------------------------------------------------------------------ #
    def extract_themes(self, responses: Sequence[str]) -> Dict[str, Any]:
        """
        Memproses sekumpulan respons survei menjadi himpunan tema global.

        Args:
            responses: Daftar teks respons yang sudah dibersihkan.

        Returns:
            Dictionary {'themes': [...]} dengan tema yang sudah digabung lintas batch.
        """
        responses = [str(r) for r in (responses or [])]
        if not responses:
            return {"themes": []}

        self.used_models = []
        self.used_embedding_model = None
        batch_results: List[List[Dict[str, Any]]] = []
        for start in range(0, len(responses), self.batch_size):
            batch = responses[start : start + self.batch_size]
            global_ids = list(range(start, start + len(batch)))
            raw = self.call_api(self.build_prompt(batch, global_ids))
            validated = self.validate_schema(raw, valid_ids=set(global_ids))
            batch_results.append(validated.get("themes", []))

        merged = self.merge_themes(batch_results)
        return {"themes": merged}

    def build_prompt(
        self,
        batch: Sequence[str],
        global_ids: Optional[Sequence[int]] = None,
    ) -> str:
        """
        Menyusun templat prompt eksekusi untuk satu batch.

        Prompt memuat: peran (role definition), aturan operasional, skema JSON
        keluaran, dan contoh few-shot.

        Args:
            batch: Daftar teks respons dalam batch.
            global_ids: ID global respons (dipakai agar LLM mengembalikan ID
                yang sudah dapat digabung lintas batch tanpa pemetaan ulang).

        Returns:
            String prompt siap kirim ke Gemini API.
        """
        batch = list(batch or [])
        if global_ids is None:
            global_ids = list(range(len(batch)))

        payload = [
            {"id": int(gid), "text": str(txt)}
            for gid, txt in zip(global_ids, batch)
        ]
        input_batch_json = json.dumps(payload, ensure_ascii=False, indent=2)

        return f"""PERAN:
Anda adalah analis data kualitatif profesional yang bertugas melakukan analisis tematik induktif pada respons survei pertanyaan terbuka.

TUGAS:
Analisis daftar respons survei berikut dan ekstraksi antara {MIN_THEMES} hingga {MAX_THEMES} tema utama yang paling representatif. Untuk setiap tema, berikan nama tema yang padat (maksimal 5 kata), deskripsi konteks 1-2 kalimat, daftar sub-tema spesifik, serta daftar ID respons yang mendukung tema tersebut.

ATURAN OPERASIONAL:
1. Deteksi bahasa dominan dari respons survei; tulis nama tema, deskripsi, dan sub-tema dalam bahasa dominan tersebut (Bahasa Indonesia atau Bahasa Inggris).
2. Hanya gunakan informasi faktual yang tertulis pada teks respons; dilarang menambahkan asumsi atau tema di luar konteks data.
3. Satu respons survei dapat dikaitkan dengan lebih dari satu tema jika memuat beberapa gagasan yang berbeda.
4. Gunakan nilai ID respons persis sesuai nomor indeks yang diberikan; dilarang membuat atau mengubah nomor ID respons.
5. Normalisasikan istilah slang, bahasa tidak baku, atau singkatan lokal ke dalam frasa baku pada penamaan tema.
6. Keluaran WAJIB berupa objek JSON murni yang valid sesuai skema yang ditentukan, tanpa pembuka, penutup, atau teks percakapan tambahan apa pun.

SKEMA FORMAT JSON KELUARAN:
{{
  "themes": [
    {{
      "theme_id": "T1",
      "theme_name": "Frasa singkat nama tema (maks 5 kata)",
      "description": "Deskripsi kontekstual tema dalam 1-2 kalimat.",
      "subthemes": ["Sub-tema 1", "Sub-tema 2"],
      "associated_response_ids": [1, 5, 12]
    }}
  ]
}}

CONTOH FEW-SHOT (DATA ILUSTRATIF):
Masukan:
[
  {{"id": 1, "text": "Penjelasan dosen sangat jelas dan komunikatif, namun tugas mingguan terasa terlalu banyak dan membebani."}},
  {{"id": 2, "text": "Materi kuliah kecerdasan buatan sangat mutakhir dan relevan dengan industri, tetapi praktikum di lab perlu ditambah."}}
]
Keluaran:
{{
  "themes": [
    {{
      "theme_id": "T1",
      "theme_name": "Beban Penugasan Akademik",
      "description": "Keluhan mahasiswa mengenai kuantitas tugas mingguan yang melebihi kapasitas belajar mandiri.",
      "subthemes": ["Beban tugas berlebih", "Manajemen waktu mahasiswa"],
      "associated_response_ids": [1]
    }},
    {{
      "theme_id": "T2",
      "theme_name": "Relevansi Kurikulum dan Fasilitas",
      "description": "Apresiasi terhadap kemutakhiran silabus kurikulum yang disertai kebutuhan peningkatan jam praktikum di laboratorium.",
      "subthemes": ["Silabus sesuai industri", "Kebutuhan fasilitas praktikum"],
      "associated_response_ids": [2]
    }}
  ]
}}

DATA RESPONS SURVEI YANG HARUS DIANALISIS:
{input_batch_json}
"""

    def call_api(self, prompt: str) -> str:
        """
        Mengirimkan prompt ke layanan LLM eksternal dengan exponential backoff.

        Rantai model cadangan dijalankan bila model utama tidak tersedia
        (HTTP 404) atau gagalServing.

        Args:
            prompt: String prompt lengkap.

        Returns:
            Teks mentah dari Gemini API.

        Raises:
            RuntimeError: Bila seluruh model pada rantai cadangan gagal.
        """
        if not self.client:
            if not self.api_key:
                raise ValueError(
                    "API Key Gemini tidak ditemukan. Harap berikan api_key atau "
                    "atur GEMINI_API_KEY pada environment variable."
                )
            if not HAS_GENAI:
                raise ImportError("Package 'google-genai' belum terinstall.")

        models_to_try = self._model_chain()
        last_exception: Optional[Exception] = None

        for model_target in models_to_try:
            backoff_sec = 2
            for attempt in range(self.max_retries):
                try:
                    config_kwargs: Dict[str, Any] = {
                        "response_mime_type": "application/json",
                        "temperature": self.temperature,
                    }
                    if self.seed is not None:
                        config_kwargs["seed"] = self.seed
                    response = self.client.models.generate_content(
                        model=model_target,
                        contents=prompt,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                    raw_text = (response.text or "").strip()
                    if not raw_text:
                        raise ValueError("Gemini API mengembalikan respons kosong.")
                    if model_target not in self.used_models:
                        self.used_models.append(model_target)
                        if model_target != self.model_name:
                            print(
                                f"[i] Model '{self.model_name}' tidak tersedia/sibuk; "
                                f"beralih ke model cadangan '{model_target}'."
                            )
                    return raw_text
                except Exception as exc:  # noqa: BLE001
                    last_exception = exc
                    message = str(exc)
                    # Model tidak tersedia -> langsung pindah ke model berikutnya.
                    if "404" in message or "NOT_FOUND" in message:
                        break
                    # Model sedang mengalami overload (503) -> ketersediaannya
                    # tidak dapat diandalkan, segera pindah ke model cadangan.
                    if "503" in message or "UNAVAILABLE" in message:
                        break
                    # Galat jaringan / HTTP 429 -> jeda eksponensial lalu coba lagi.
                    if attempt < self.max_retries - 1:
                        time.sleep(backoff_sec)
                        backoff_sec *= 2

        raise RuntimeError(
            f"Gagal memanggil Gemini API pada seluruh model cadangan {models_to_try}. "
            f"Galat terakhir: {last_exception}"
        ) from last_exception

    def validate_schema(
        self,
        raw: str,
        valid_ids: Optional[set] = None,
    ) -> Dict[str, Any]:
        """
        Membersihkan pembungkus blok kode Markdown, meng-parse JSON, serta
        memeriksa keberadaan dan tipe kelima kunci wajib.

        Args:
            raw: Teks mentah keluaran LLM.
            valid_ids: Himpunan ID respons yang sah pada batch terkait. Bila
                diberikan, associated_response_ids di luar himpunan tersebut
                dibuang.

        Returns:
            Dictionary {'themes': [...]} yang lolos validasi skema.
        """
        text = self._strip_code_fence(raw)
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return {"themes": []}

        if isinstance(data, list):
            themes_list = data
        elif isinstance(data, dict):
            themes_list = data.get("themes", []) or []
        else:
            return {"themes": []}

        valid_themes: List[Dict[str, Any]] = []
        for i, t in enumerate(themes_list, start=1):
            if not isinstance(t, dict):
                continue

            theme_id = str(t.get("theme_id") or f"T{i}")
            theme_name = str(t.get("theme_name") or f"Tema {i}")
            description = str(t.get("description") or "")

            subthemes = t.get("subthemes") or []
            if isinstance(subthemes, str):
                subthemes = [subthemes]
            if not isinstance(subthemes, (list, tuple)):
                subthemes = []
            subthemes = [str(s).strip() for s in subthemes if str(s).strip()]

            assoc_ids: List[int] = []
            for x in t.get("associated_response_ids") or []:
                try:
                    value = int(x)
                except (TypeError, ValueError):
                    continue
                if valid_ids is not None and value not in valid_ids:
                    continue
                if value not in assoc_ids:
                    assoc_ids.append(value)

            valid_themes.append(
                {
                    "theme_id": theme_id,
                    "theme_name": theme_name,
                    "description": description,
                    "subthemes": subthemes,
                    "associated_response_ids": assoc_ids,
                }
            )

        return {"themes": valid_themes}

    def merge_themes(
        self,
        batch_results: Sequence[Sequence[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """
        Menggabungkan dan membatasi tema lintas batch (Algoritma 3.1).

        Tahap A menggabungkan tema serupa lintas batch berdasarkan kemiripan
        kosinus embedding >= theta. Tahap B menyaring tema dengan dukungan di
        bawah s_min ke tema penampung "Lainnya" dan menggabungkan pasangan tema
        paling mirip secara berulang hingga jumlah tema tidak melebihi M.

        Args:
            batch_results: Daftar hasil per batch, masing-masing berisi daftar tema.

        Returns:
            Daftar tema global dengan theme_id yang sudah dinomori ulang.
        """
        candidates: List[Dict[str, Any]] = []
        for batch in batch_results or []:
            for theme in batch or []:
                candidates.append(
                    {
                        "theme_name": str(theme.get("theme_name") or ""),
                        "description": str(theme.get("description") or ""),
                        "subthemes": list(theme.get("subthemes") or []),
                        "associated_response_ids": list(
                            theme.get("associated_response_ids") or []
                        ),
                    }
                )

        if not candidates:
            return []

        # --- Tahap A: Penggabungan tema serupa ---
        texts = [f"{c['theme_name']}. {c['description']}".strip() for c in candidates]
        vectors = self.embed_content(texts)

        order = sorted(
            range(len(candidates)),
            key=lambda i: len(candidates[i]["associated_response_ids"]),
            reverse=True,
        )

        merged: List[Dict[str, Any]] = []
        merged_vecs: List[List[float]] = []

        for idx in order:
            cand = candidates[idx]
            vec = vectors[idx]

            if not merged:
                merged.append(self._copy_theme(cand))
                merged_vecs.append(vec)
                continue

            sims = [self._cosine(vec, mv) for mv in merged_vecs]
            best = max(range(len(sims)), key=lambda i: sims[i])

            if sims[best] >= self.merge_threshold:
                target = merged[best]
                target["associated_response_ids"] = self._union_items(
                    target["associated_response_ids"],
                    cand["associated_response_ids"],
                )
                target["subthemes"] = self._union_items(
                    target["subthemes"],
                    cand["subthemes"],
                )
                merged_vecs[best] = self._normalize(
                    [a + b for a, b in zip(merged_vecs[best], vec)]
                )
            else:
                merged.append(self._copy_theme(cand))
                merged_vecs.append(vec)

        # --- Tahap B: Pembatasan jumlah tema ---
        if self.min_support is not None or self.max_themes is not None:
            merged = self._limit_themes(merged, merged_vecs)
        else:
            merged.sort(
                key=lambda t: len(t["associated_response_ids"]),
                reverse=True,
            )

        for i, theme in enumerate(merged, start=1):
            theme["theme_id"] = f"T{i}"

        return merged

    def _limit_themes(
        self,
        themes: List[Dict[str, Any]],
        vectors: List[List[float]],
    ) -> List[Dict[str, Any]]:
        """
        Menjalankan Tahap B Algoritma 3.1: memindahkan tema berdukungan < s_min
        ke tema penampung 'Lainnya' dan menggabungkan pasangan tema paling mirip
        hingga jumlah tema akhir tidak melebihi M (max_themes).
        """
        others_ids: List[Any] = []
        others_subthemes: List[str] = []

        # B1: Penyaringan dukungan minimum (s_min)
        if self.min_support is not None:
            kept: List[Dict[str, Any]] = []
            kept_vecs: List[List[float]] = []
            for theme, vec in zip(themes, vectors):
                if len(theme["associated_response_ids"]) < self.min_support:
                    others_ids = self._union_items(
                        others_ids, theme["associated_response_ids"]
                    )
                    others_subthemes = self._union_items(
                        others_subthemes,
                        [theme["theme_name"]] if theme["theme_name"] else [],
                        theme["subthemes"],
                    )
                else:
                    kept.append(theme)
                    kept_vecs.append(vec)
            themes, vectors = kept, kept_vecs

        # B2-B3: Penggabungan berulang hingga |T| <= M_efektif
        if self.max_themes is not None:
            has_others = bool(others_ids or others_subthemes)
            m_effective = max(0, self.max_themes - 1 if has_others else self.max_themes)

            while len(themes) > m_effective and len(themes) >= 2:
                best_pair: Optional[Tuple[int, int]] = None
                best_score: Tuple[float, int] = (-float("inf"), -1)

                for i in range(len(themes)):
                    for j in range(i + 1, len(themes)):
                        sim = self._cosine(vectors[i], vectors[j])
                        combined_count = len(
                            self._union_items(
                                themes[i]["associated_response_ids"],
                                themes[j]["associated_response_ids"],
                            )
                        )
                        score = (sim, combined_count)
                        if score > best_score:
                            best_score = score
                            best_pair = (i, j)

                if best_pair is None:
                    break

                i, j = best_pair
                # Pertahankan tema dengan dukungan lebih besar sebagai induk (a).
                if len(themes[j]["associated_response_ids"]) > len(
                    themes[i]["associated_response_ids"]
                ):
                    idx_a, idx_b = j, i
                else:
                    idx_a, idx_b = i, j

                theme_a = themes[idx_a]
                theme_b = themes[idx_b]
                n_a = max(1, len(theme_a["associated_response_ids"]))
                n_b = max(1, len(theme_b["associated_response_ids"]))

                theme_a["associated_response_ids"] = self._union_items(
                    theme_a["associated_response_ids"],
                    theme_b["associated_response_ids"],
                )
                theme_a["subthemes"] = self._union_items(
                    theme_a["subthemes"],
                    [theme_b["theme_name"]] if theme_b["theme_name"] else [],
                    theme_b["subthemes"],
                )
                vectors[idx_a] = self._normalize(
                    [
                        n_a * va + n_b * vb
                        for va, vb in zip(vectors[idx_a], vectors[idx_b])
                    ]
                )

                del themes[idx_b]
                del vectors[idx_b]

        themes.sort(
            key=lambda t: len(t["associated_response_ids"]),
            reverse=True,
        )

        if others_ids or others_subthemes:
            themes.append(
                {
                    "theme_id": "",
                    "theme_name": "Lainnya",
                    "description": (
                        "Kumpulan tema dengan dukungan respons di bawah ambang minimum."
                    ),
                    "subthemes": others_subthemes,
                    "associated_response_ids": others_ids,
                }
            )

        return themes

    # ------------------------------------------------------------------ #
    # Embedding                                                          #
    # ------------------------------------------------------------------ #
    def embed_content(self, texts: Sequence[str]) -> List[List[float]]:
        """
        Menghasilkan vektor embedding untuk kumpulan teks (nama + deskripsi tema).

        Bila model embedding tidak dapat diakses, modul turun ke vektor berbasis
        bag-of-words deterministik agar penggabungan tema tetap berjalan.

        Args:
            texts: Daftar teks yang akan di-embed.

        Returns:
            Daftar vektor numerik (sudah dinormalisasi ke panjang 1).
        """
        texts = [str(t) for t in (texts or [])]
        if not texts:
            return []

        if self.client:
            for model_target in self._embedding_chain():
                try:
                    result = self.client.models.embed_content(
                        model=model_target,
                        contents=texts,
                    )
                    vectors = [
                        [float(x) for x in emb.values]
                        for emb in result.embeddings
                    ]
                    if len(vectors) == len(texts):
                        self.used_embedding_model = model_target
                        return [self._normalize(v) for v in vectors]
                except Exception:  # noqa: BLE001
                    continue

        self.used_embedding_model = "local_bow_fallback"
        return [self._normalize(self._local_vector(t)) for t in texts]

    # ------------------------------------------------------------------ #
    # Helper                                                             #
    # ------------------------------------------------------------------ #
    def _model_chain(self) -> List[str]:
        chain = [self.model_name]
        for m in self.MODEL_FALLBACKS:
            if m not in chain:
                chain.append(m)
        return chain

    def _embedding_chain(self) -> List[str]:
        chain = [self.embedding_model]
        for m in self.EMBEDDING_FALLBACKS:
            if m not in chain:
                chain.append(m)
        return chain

    @staticmethod
    def _strip_code_fence(raw: str) -> str:
        """Membuang pembungkus blok kode Markdown dari keluaran LLM."""
        text = str(raw or "").strip()
        text = re.sub(r"^```(?:json|JSON)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        return text.strip()

    @staticmethod
    def _union_items(*sequences: Sequence[Any]) -> List[Any]:
        """Menggabungkan urutan item secara terurut tanpa duplikasi."""
        seen = set()
        result: List[Any] = []
        for seq in sequences:
            for item in seq or []:
                if item not in seen:
                    seen.add(item)
                    result.append(item)
        return result

    @staticmethod
    def _copy_theme(theme: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "theme_id": theme.get("theme_id", ""),
            "theme_name": theme["theme_name"],
            "description": theme["description"],
            "subthemes": list(theme["subthemes"]),
            "associated_response_ids": list(theme["associated_response_ids"]),
        }

    @staticmethod
    def _normalize(vector: Sequence[float]) -> List[float]:
        values = [float(v) for v in vector]
        norm = math.sqrt(sum(v * v for v in values))
        if norm == 0:
            return values
        return [v / norm for v in values]

    @staticmethod
    def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
        if not a or not b:
            return 0.0
        n = min(len(a), len(b))
        return float(sum(a[i] * b[i] for i in range(n)))

    @staticmethod
    def _local_vector(text: str, dim: int = 256) -> List[float]:
        """Cadangan embedding lokal deterministik (hashing trick) bila API embed tidak tersedia."""
        vec = [0.0] * dim
        tokens = re.findall(r"[a-z0-9]+", str(text).lower())
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little") % dim
            vec[h] += 1.0
        return vec

LLMEngine = LLMExtractionEngine
