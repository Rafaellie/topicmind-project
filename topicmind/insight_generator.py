"""
Modul AI Insight Generator (Tahap 4, opsional).

Kelas InsightGenerator menerjemahkan temuan Topic Graph menjadi narasi wawasan
berbasis AI. Alur kerja sesuai rancangan subbab 3.5 pada naskah:

    Fakta graf (deterministik) -> prompt kedua -> JSON wawasan
    -> Validasi skema + kecocokan angka terhadap fakta graf
    -> retry -> fallback (panel wawasan diabaikan, mind map tetap dihasilkan)

Modul ini memanggil Gemini API (google-genai). Kunci API wajib berasal dari
environment variable GEMINI_API_KEY (tidak boleh dikodekan keras dalam berkas
manapun).
"""

import json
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

#: Kunci wajib pada skema JSON wawasan tingkat atas.
REQUIRED_INSIGHT_KEYS = (
    "ringkasan_eksekutif",
    "pola_relasional",
    "rekomendasi",
    "fakta",
)

#: Kunci wajib pada objek 'fakta' dalam skema JSON wawasan.
REQUIRED_FAKTA_KEYS = (
    "total_tanggapan",
    "total_tema",
    "tema_dominan",
    "pasangan_terkuat",
    "tema_mandiri",
    "tau",
)

#: Kunci numerik dalam 'fakta' yang harus cocok dengan fakta graf (toleransi 1e-6).
NUMERIC_FAKTA_KEYS = (
    ("total_tanggapan", "int"),
    ("total_tema", "int"),
    ("tema_dominan.jumlah_respons", "int"),
    ("tema_dominan.persentase", "float"),
    ("pasangan_terkuat.jaccard", "float"),
    ("pasangan_terkuat.jumlah_respons", "int"),
    ("tau", "float"),
)

#: Rentang jumlah rekomendasi yang diharapkan.
MIN_RECOMMENDATIONS = 1
MAX_RECOMMENDATIONS = 5

#: Rantai model cadangan bila model utama tidak tersedia / sedang sibuk.
MODEL_FALLBACKS = (
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
)

#: Toleransi perbandingan angka fakta graf vs angka dalam keluaran LLM.
NUMERIC_TOLERANCE = 1e-6


class InsightGenerator:
    """
    Generator wawasan tematik berbasis LLM untuk Tahap 4 (opsional).

    Atribut Utama:
        1) api_key (str): kunci Gemini API (dibaca dari GEMINI_API_KEY bila None).
        2) model_name (str): nama model Gemini utama.
        3) temperature (float): parameter pembangkitan (0,2).
        4) max_retries (int): batas percobaan ulang pada galat jaringan/HTTP 429.
        5) insights (dict | None): hasil wawasan terakhir yang dihasilkan.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-3.8-flash",
        temperature: float = 0.2,
        max_retries: int = 3,
        seed: Optional[int] = 42,
    ):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model_name = model_name
        self.temperature = float(temperature)
        self.max_retries = int(max_retries)
        self.seed = int(seed) if seed is not None else None
        self.last_used_model: Optional[str] = None

        self.client = None
        if self.api_key and HAS_GENAI:
            self.client = genai.Client(api_key=self.api_key)

        self.insights: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ #
    # Metode Utama                                                       #
    # ------------------------------------------------------------------ #
    def generate(
        self,
        graph: Any,
        themes_data: Optional[Dict[str, Any]] = None,
        responses: Optional[Sequence[Any]] = None,
        tau: float = 0.15,
    ) -> Optional[Dict[str, Any]]:
        """
        Menghasilkan wawasan tematik dari graf topologi.

        Alur: ekstrak fakta deterministik -> susun prompt kedua -> panggil
        Gemini API -> validasi skema + kecocokan angka -> retry pada gagal ->
        fallback (mengembalikan None bila validasi terus gagal).

        Args:
            graph: Objek nx.Graf hasil GraphBuilder (tanpa simpul akar).
            themes_data: Hasil ekstraksi tema {'themes': [...]}.
            responses: Daftar respons {'id', 'row_index', 'text'}.
            tau: Nilai ambang co-occurrence saat ini.

        Returns:
            Dictionary wawasan bila sukses, None bila gagal (fallback) agar
            Tahap 5 tetap dapat dijalankan tanpa panel wawasan.
        """
        self.insights = None
        self.last_used_model = None
        if not self.client:
            # Tidak ada klien API -> tidak dapat menghasilkan wawasan berbasis LLM.
            return None

        themes_list = list((themes_data or {}).get("themes", []) or [])
        facts = self._extract_facts(graph, themes_list, responses, tau)

        last_exception: Optional[Exception] = None
        for _attempt in range(max(1, self.max_retries)):
            try:
                prompt = self._build_prompt(facts)
                raw = self._call_api(prompt)
                insights = self._validate_insights(raw, facts)
                if insights is not None:
                    self.insights = insights
                    return insights
            except Exception as exc:  # noqa: BLE001
                last_exception = exc
                message = str(exc)
                if "404" in message or "NOT_FOUND" in message:
                    break  # model tidak tersedia -> coba model cadangan pada percobaan berikutnya
                if "503" in message or "UNAVAILABLE" in message:
                    break  # overload -> segera pindah model cadangan
                # Galat jaringan / HTTP 429 -> coba lagi pada loop berikutnya
                continue

        # Fallback: validasi gagal terus-menerus, lanjut ke Tahap 5 tanpa panel wawasan.
        self.insights = None
        return None

    def get_insights(self) -> Optional[Dict[str, Any]]:
        """Mengembalikan hasil wawasan terakhir (None bila belum ada/gagal)."""
        return self.insights

    # ------------------------------------------------------------------ #
    # Ekstraksi Fakta Graf (Deterministik)                               #
    # ------------------------------------------------------------------ #
    def _extract_facts(
        self,
        graph: Any,
        themes_list: List[Dict[str, Any]],
        responses: Optional[Sequence[Any]],
        tau: float,
    ) -> Dict[str, Any]:
        total_responses = int(
            graph.graph.get("n_responses", len(responses or [])) or 0
        )
        total_themes = len(themes_list)

        # Tema dominan (banyak respons).
        sorted_themes = sorted(
            themes_list,
            key=lambda t: len(t.get("associated_response_ids") or []),
            reverse=True,
        )
        dominant = sorted_themes[0] if sorted_themes else {}
        dominant_assoc = list(dominant.get("associated_response_ids") or [])
        dominant_count = len(dominant_assoc)
        dominant_pct = round((dominant_count / max(1, total_responses)) * 100, 1) if total_responses else 0.0

        # Relasi co-occurrence terkuat.
        all_co = list(graph.graph.get("all_cooccurrence_edges", []) or [])
        strongest_pair = None
        if all_co:
            best = max(all_co, key=lambda e: float(e[2]) if len(e) > 2 else 0.0)
            u_id, v_id, j_value = str(best[0]), str(best[1]), float(best[2])
            u_label = self._node_label(graph, u_id)
            v_label = self._node_label(graph, v_id)
            co_count = int(best[3]) if len(best) > 3 else 0
            strongest_pair = {
                "tema_a": u_label or u_id,
                "tema_b": v_label or v_id,
                "tema_a_id": u_id,
                "tema_b_id": v_id,
                "jaccard": round(j_value, 4),
                "jumlah_respons": co_count,
            }

        # Tema mandiri (tidak memiliki sisi co-occurrence aktif pada tau).
        active_theme_ids = set()
        for u, v, *rest in all_co:
            j_value = float(rest[0]) if rest else 0.0
            if j_value >= tau:
                active_theme_ids.add(str(u))
                active_theme_ids.add(str(v))
        all_theme_ids = {str(t.get("theme_id") or f"T{i+1}") for i, t in enumerate(themes_list)}
        independent_themes = sorted(
            t.get("theme_name") or t.get("theme_id") or f"T{i+1}"
            for i, t in enumerate(themes_list)
            if str(t.get("theme_id") or f"T{i+1}") not in active_theme_ids
        )

        # Ringkasan klaster (jika tersedia).
        cluster_ids = set()
        for t in themes_list:
            c = t.get("cluster")
            if c is not None:
                cluster_ids.add(c)

        return {
            "total_tanggapan": total_responses,
            "total_tema": total_themes,
            "tema_dominan": {
                "nama": dominant.get("theme_name") or dominant.get("label") or "Tema Utama",
                "jumlah_respons": dominant_count,
                "persentase": dominant_pct,
                "deskripsi": dominant.get("description", ""),
            },
            "pasangan_terkuat": strongest_pair,
            "tema_mandiri": independent_themes,
            "tau": float(tau),
            "jumlah_klaster": len(cluster_ids),
            "daftar_tema": [
                {
                    "id": str(t.get("theme_id") or f"T{i+1}"),
                    "nama": t.get("theme_name") or f"Tema {i+1}",
                    "jumlah_respons": len(t.get("associated_response_ids") or []),
                }
                for i, t in enumerate(themes_list)
            ],
        }

    @staticmethod
    def _node_label(graph: Any, node_id: str) -> str:
        try:
            return str(graph.nodes[node_id].get("label", node_id))
        except Exception:
            return node_id

    # ------------------------------------------------------------------ #
    # Susunan Prompt Kedua                                               #
    # ------------------------------------------------------------------ #
    def _build_prompt(self, facts: Dict[str, Any]) -> str:
        daftar_tema = "\n".join(
            f"- {item['nama']} ({item['jumlah_respons']} respons)" for item in facts["daftar_tema"]
        ) or "- (tidak ada tema)"
        mandiri = ", ".join(facts["tema_mandiri"]) if facts["tema_mandiri"] else "(tidak ada)"
        pasangan = facts["pasangan_terkuat"]
        if pasangan:
            pasangan_teks = (
                f"'{pasangan['tema_a']}' <-> '{pasangan['tema_b']}' "
                f"(J = {pasangan['jaccard']:.3f}, {pasangan['jumlah_respons']} respons bersamaan)"
            )
        else:
            pasangan_teks = "(tidak ada pasangan tema yang saling berkaitan kuat)"

        return f"""PERAN
Anda adalah analis data kualitatif senior yang menyajikan wawasan tematik dari hasil
analisis mind map survei respons terbuka.

TUGAS
Berdasarkan FAKTA GRAF di bawah ini, tulis ringkasan eksekutif, pola relasional,
dan rekomendasi tindak lanjut dalam bahasa Indonesia. Hasilkan HANYA objek JSON
menurut skema yang ditentukan, tanpa teks di luar JSON.

FAKTA GRAF (yang harus cocok secara numerik dengan keluaran Anda):
- Total tanggapan survei: {facts['total_tanggapan']}
- Total tema teridentifikasi: {facts['total_tema']}
- Tema dominan: {facts['tema_dominan']['nama']} ({facts['tema_dominan']['jumlah_respons']} respons, {facts['tema_dominan']['persentase']}%)
- Pasangan tema terkuat: {pasangan_teks}
- Tema mandiri (tanpa sisi co-occurrence aktif pada tau): {mandiri}
- Ambang batas co-occurrence (tau): {facts['tau']}
- Daftar tema lengkap:
{daftar_tema}

ATURAN
1. Gunakan HANYA fakta di atas; jangan menambah angka atau tema yang tidak tercantum.
2. Angka dalam kunci 'fakta' HARUS sama dengan fakta graf (total_tanggapan, total_tema,
   tema_dominan.jumlah_respons/persentase, pasangan_terkuat.jaccard/jumlah_respons, tau).
3. Tema mandiri harus sama persis dengan daftar di atas.
4. Berikan {MIN_RECOMMENDATIONS} sampai {MAX_RECOMMENDATIONS} rekomendasi yang konkret.
5. Keluarkan HANYA JSON, tanpa penjelasan di luar JSON.

SKEMA KELUARAN
{{
  "ringkasan_eksekutif": "string (2-4 kalimat)",
  "pola_relasional": "string (1-3 kalimat)",
  "rekomendasi": ["string", "..."],
  "fakta": {{
    "total_tanggapan": {facts['total_tanggapan']},
    "total_tema": {facts['total_tema']},
    "tema_dominan": {{
      "nama": "{facts['tema_dominan']['nama']}",
      "jumlah_respons": {facts['tema_dominan']['jumlah_respons']},
      "persentase": {facts['tema_dominan']['persentase']}
    }},
    "pasangan_terkuat": {json.dumps(pasangan, ensure_ascii=False) if pasangan else "null"},
    "tema_mandiri": {json.dumps(facts['tema_mandiri'], ensure_ascii=False)},
    "tau": {facts['tau']}
  }}
}}
"""

    # ------------------------------------------------------------------ #
    # Pemanggilan API                                                    #
    # ------------------------------------------------------------------ #
    def _model_chain(self) -> List[str]:
        chain = [self.model_name]
        for m in MODEL_FALLBACKS:
            if m not in chain:
                chain.append(m)
        return chain

    def _call_api(self, prompt: str) -> str:
        if not self.client:
            raise RuntimeError("Klien Gemini API tidak tersedia (API key belum diatur).")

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
                    self.last_used_model = model_target
                    if model_target != self.model_name:
                        print(
                            f"[i] Model insight '{self.model_name}' tidak tersedia/sibuk; "
                            f"beralih ke model cadangan '{model_target}'."
                        )
                    return raw_text
                except Exception as exc:  # noqa: BLE001
                    last_exception = exc
                    message = str(exc)
                    if "404" in message or "NOT_FOUND" in message:
                        break
                    if "503" in message or "UNAVAILABLE" in message:
                        break
                    if attempt < self.max_retries - 1:
                        time.sleep(backoff_sec)
                        backoff_sec *= 2

        raise RuntimeError(
            f"Gagal memanggil Gemini API untuk insight pada seluruh model cadangan {models_to_try}. "
            f"Galat terakhir: {last_exception}"
        ) from last_exception

    # ------------------------------------------------------------------ #
    # Validasi Skema + Kecocokan Angka                                   #
    # ------------------------------------------------------------------ #
    def _strip_code_fence(self, raw: str) -> str:
        text = str(raw or "").strip()
        text = re.sub(r"^```(?:json|JSON)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        return text.strip()

    @staticmethod
    def _get_nested(obj: Dict[str, Any], dotted_key: str) -> Any:
        cur: Any = obj
        for part in dotted_key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return None
            cur = cur[part]
        return cur

    def _validate_insights(
        self, raw: str, facts: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        text = self._strip_code_fence(raw)
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None

        if not isinstance(data, dict):
            return None

        # 1. Kunci wajib tingkat atas.
        for key in REQUIRED_INSIGHT_KEYS:
            if key not in data:
                return None
        if not isinstance(data.get("rekomendasi"), list):
            return None
        if not (MIN_RECOMMENDATIONS <= len(data["rekomendasi"]) <= MAX_RECOMMENDATIONS):
            return None

        fakta = data.get("fakta")
        if not isinstance(fakta, dict):
            return None
        for key in REQUIRED_FAKTA_KEYS:
            if key not in fakta:
                return None

        # 2. Kecocokan angka dengan fakta graf.
        expected = {
            "total_tanggapan": ("int", facts["total_tanggapan"]),
            "total_tema": ("int", facts["total_tema"]),
            "tema_dominan.jumlah_respons": ("int", facts["tema_dominan"]["jumlah_respons"]),
            "tema_dominan.persentase": ("float", facts["tema_dominan"]["persentase"]),
            "tau": ("float", facts["tau"]),
        }
        if fakta.get("pasangan_terkuat") is not None:
            expected["pasangan_terkuat.jaccard"] = ("float", facts["pasangan_terkuat"]["jaccard"])
            expected["pasangan_terkuat.jumlah_respons"] = ("int", facts["pasangan_terkuat"]["jumlah_respons"])

        for dotted_key, (tipe, nilai_harapan) in expected.items():
            nilai = self._get_nested(fakta, dotted_key)
            if nilai is None:
                return None
            try:
                nilai = int(nilai) if tipe == "int" else float(nilai)
            except (TypeError, ValueError):
                return None
            if abs(nilai - nilai_harapan) > NUMERIC_TOLERANCE:
                return None

        # 3. Tema mandiri harus sama.
        mandiri_llm = [str(x).strip() for x in fakta.get("tema_mandiri", []) if str(x).strip()]
        if sorted(mandiri_llm) != sorted(facts["tema_mandiri"]):
            return None

        # 4. Tema dominan nama harus cocok (toleransi penulisan ringan).
        if str(fakta.get("tema_dominan", {}).get("nama", "")).strip().lower() != str(
            facts["tema_dominan"]["nama"]
        ).strip().lower():
            return None

        return {
            "ringkasan_eksekutif": str(data.get("ringkasan_eksekutif", "")).strip(),
            "pola_relasional": str(data.get("pola_relasional", "")).strip(),
            "rekomendasi": [str(r).strip() for r in data.get("rekomendasi", []) if str(r).strip()],
            "fakta": fakta,
        }
