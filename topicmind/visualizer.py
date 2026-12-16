"""
Modul Perenderan Visualisasi Mind Map (Tahap 5).

Tanggung jawab modul ini adalah mengubah objek graf NetworkX menjadi dokumen
HTML interaktif mandiri: menambahkan simpul akar beserta sisi hierarkis,
menentukan klaster tema untuk pewarnaan, menghitung tata letak dengan
algoritma fisika Barnes-Hut, serta menyisipkan JavaScript untuk slider ambang
tau, jendela modal detail tema beserta kutipan respons asli, dan
AI-Generated Insight Panel untuk sintesis wawasan cerdas berbasis graf.
"""

import html as html_lib
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
from pyvis.network import Network

try:
    from IPython.display import HTML, display
    HAS_IPYTHON = True
except ImportError:  # pragma: no cover
    HTML = None
    display = None
    HAS_IPYTHON = False

#: Palet warna akademik per klaster tema (color coding).
CLUSTER_PALETTE = [
    {"background": "#2563eb", "border": "#1d4ed8", "highlight": "#3b82f6"},  # Vibrant Blue
    {"background": "#16a34a", "border": "#15803d", "highlight": "#22c55e"},  # Forest Green
    {"background": "#d97706", "border": "#b45309", "highlight": "#f59e0b"},  # Amber / Warm Orange
    {"background": "#9333ea", "border": "#7e22ce", "highlight": "#a855f7"},  # Purple
    {"background": "#0891b2", "border": "#0e7490", "highlight": "#06b6d4"},  # Cyan / Teal
    {"background": "#dc2626", "border": "#b91c1c", "highlight": "#ef4444"},  # Red
    {"background": "#4f46e5", "border": "#4338ca", "highlight": "#6366f1"},  # Indigo
    {"background": "#059669", "border": "#047857", "highlight": "#10b981"},  # Emerald
    {"background": "#ea580c", "border": "#c2410c", "highlight": "#f97316"},  # Deep Orange
    {"background": "#475569", "border": "#334155", "highlight": "#64748b"},  # Slate
]

#: Warna simpul akar (kontras navy gelap).
ROOT_COLOR = {"background": "#1e3a5f", "border": "#0f2744", "highlight": "#2a4d7a"}

#: Pengenal simpul akar (v_root) pada graf Mind Map.
ROOT_ID = "ROOT"


class MindMapVisualizer:
    """
    Modul visualisasi Automatic Mind Map interaktif berbasis Pyvis dan HTML Renderer,
    dilengkapi kartu kendali slider ambang tau, legenda klaster, jendela modal
    detail tema dan kutipan respons asli (Gambar 3.8 & 3.9), serta AI-Generated Insight Panel.
    """

    def __init__(self, height: str = "760px", width: str = "100%"):
        # ``height`` hanya menentukan tinggi bingkai (iframe) saat show_inline() di
        # notebook. Kanvas graf selalu mengisi seluruh jendela/bingkai (100vh).
        self.height = height
        self.width = width

    def render(
        self,
        graph: nx.Graph,
        themes: Optional[Dict[str, Any]] = None,
        responses: Optional[Sequence[Any]] = None,
        output_filepath: str = "mindmap_output.html",
        notebook: bool = False,
        title: Optional[str] = None,
        tau: Optional[float] = None,
        meta: Optional[Dict[str, Any]] = None,
        insights: Optional[Dict[str, Any]] = None,
    ) -> str:
        # Kanvas selalu setinggi jendela (atau bingkai iframe di notebook). Tinggi
        # piksel tetap di sini justru membuat graf kecil bila bingkai lebih tinggi.
        canvas_height = "100vh"
        net = Network(
            height=canvas_height,
            width=self.width,
            directed=False,
            notebook=notebook,
            cdn_resources="remote",
        )

        G = self.add_root_node(graph.copy(), title=title)
        clusters = self.assign_clusters(G)
        cluster_ids = sorted({c for c in clusters.values() if c is not None})
        tau_value = float(tau if tau is not None else G.graph.get("tau", 0.15))

        response_index = self._build_response_index(responses)
        total_responses = len(response_index) or int(G.graph.get("n_responses", 0) or 1)

        nodes_payload: Dict[str, Dict[str, Any]] = {}
        theme_count = 0

        for node_id, attrs in G.nodes(data=True):
            node_type = attrs.get("node_type", "theme")
            label = attrs.get("label", str(node_id))
            desc = attrs.get("description", "")
            subthemes = list(attrs.get("subthemes", []) or [])
            resp_count = int(attrs.get("response_count", 0) or 0)
            assoc_ids = list(attrs.get("associated_response_ids", []) or [])

            if node_type == "root":
                color_scheme = ROOT_COLOR
                size = 56
                display_label = self._wrap_text(f"{label}\n({total_responses} respons)", 26)
                font_color = "#ffffff"
                font_size = 22
            else:
                cluster = clusters.get(node_id)
                palette_idx = cluster_ids.index(cluster) if cluster in cluster_ids else 0
                color_scheme = CLUSTER_PALETTE[palette_idx % len(CLUSTER_PALETTE)]
                # Ukuran simpul minimum diperbesar agar tetap terbaca meski data sedikit
                size = max(42, min(70, 36 + (resp_count / max(1, total_responses)) * 80))
                display_label = self._wrap_text(label, 18)
                font_color = "#ffffff"
                font_size = 22
                theme_count += 1

            quotes = []
            for idx in assoc_ids:
                record = response_index.get(int(idx))
                if record is not None:
                    quotes.append({
                        "id": int(idx),
                        "row_index": record.get("row_index"),
                        "text": record.get("text", ""),
                    })

            # Ambil relasi co-occurrence lengkap (dari GraphBuilder jika ada)
            all_connections = attrs.get("all_connections")
            if all_connections is None:
                all_connections = self._theme_connections(G, node_id)

            nodes_payload[str(node_id)] = {
                "id": str(node_id),
                "label": label,
                "node_type": node_type,
                "description": desc,
                "subthemes": subthemes,
                "response_count": resp_count,
                "total_responses": total_responses,
                "percentage": round((resp_count / max(1, total_responses)) * 100, 1),
                "quotes": quotes,
                "cluster": clusters.get(node_id),
                "color": color_scheme["background"],
                "connections": all_connections,
            }

            net.add_node(
                n_id=str(node_id),
                label=display_label,
                title=self._build_tooltip(
                    label,
                    desc,
                    subthemes,
                    resp_count,
                    total_responses,
                    node_id=None if node_type == "root" else str(node_id),
                ),
                size=size,
                color={
                    "background": color_scheme["background"],
                    "border": color_scheme["border"],
                    "highlight": {
                        "background": color_scheme["highlight"],
                        "border": "#ffffff",
                    },
                },
                shape="ellipse",
                borderWidth=3 if node_type == "root" else 2,
                font={
                    "color": font_color,
                    "size": font_size,
                    "face": "Segoe UI, Calibri, Arial, sans-serif",
                    "bold": {"color": font_color},
                    "vadjust": 0,
                },
                **({"x": 0, "y": 0, "fixed": True} if node_type == "root" else {}),
            )

        # 4. Tambahkan sisi graf:
        # a) Sisi Hierarkis: Akar -> Tema (abu-abu tipis tanpa label)
        for u, v, attrs in G.edges(data=True):
            if attrs.get("edge_type") == "hierarchical":
                net.add_edge(
                    str(u),
                    str(v),
                    value=1.0,
                    title="Sisi Hierarkis: Simpul Akar → Tema",
                    color="#cbd5e1",
                    width=1.4,
                    dashes=False,
                    smooth=True,
                )

        # b) Sisi Co-occurrence berbobot J (lengkap dengan label nilai J dan pewarnaan klaster)
        all_co_edges = G.graph.get("all_cooccurrence_edges")
        if not all_co_edges:
            # Fallback jika belum tersimpan di graph metadata
            all_co_edges = []
            for u, v, attrs in G.edges(data=True):
                if attrs.get("edge_type") == "cooccurrence":
                    w = float(attrs.get("weight", 0.0))
                    all_co_edges.append((str(u), str(v), w, 0))

        total_co_edges_count = len(all_co_edges)
        for item in all_co_edges:
            u, v = str(item[0]), str(item[1])
            weight = float(item[2])
            is_active = weight >= tau_value

            cluster = clusters.get(u)
            palette_idx = cluster_ids.index(cluster) if cluster in cluster_ids else 0
            base_color = CLUSTER_PALETTE[palette_idx % len(CLUSTER_PALETTE)]["background"]
            edge_color = self._hex_to_rgba(base_color, 0.75)
            width_val = max(2.0, min(10.0, weight * 16))

            net.add_edge(
                u,
                v,
                value=weight,
                label=f"{weight:.2f}",
                font={
                    "size": 11,
                    "color": "#1e3a8a",
                    "face": "Segoe UI, sans-serif",
                    "background": "#ffffff",
                    "strokeWidth": 0,
                    "align": "horizontal",
                },
                title=f"Jaccard J = {weight:.3f}",
                color=edge_color,
                width=width_val,
                hidden=not is_active,
                smooth=True,
            )

        # 5. Konfigurasi fisika Barnes-Hut (Tahap 4d)
        net.set_options("""
        var options = {
          "nodes": {
            "borderWidth": 2,
            "shadow": {
              "enabled": true,
              "color": "rgba(31, 56, 100, 0.15)",
              "size": 8,
              "x": 1,
              "y": 2
            },
            "font": {
              "size": 14,
              "face": "Segoe UI, Calibri, Arial, sans-serif"
            }
          },
          "edges": {
            "smooth": {
              "type": "continuous",
              "roundness": 0.25
            },
            "hoverWidth": 2.5,
            "font": {
              "size": 12,
              "background": "white"
            }
          },
          "physics": {
            "barnesHut": {
              "gravitationalConstant": -6000,
              "centralGravity": 0.15,
              "springLength": 280,
              "springConstant": 0.035,
              "damping": 0.85,
              "avoidOverlap": 0.80
            },
            "maxVelocity": 60,
            "minVelocity": 0.5,
            "solver": "barnesHut",
            "enabled": true,
            "stabilization": {
              "enabled": true,
              "iterations": 500,
              "updateInterval": 20,
              "fit": true
            }
          },
          "interaction": {
            "hover": true,
            "tooltipDelay": 120,
            "hideEdgesOnDrag": false,
            "navigationButtons": false,
            "keyboard": false
          }
        }
        """)

        net.save_graph(output_filepath)

        with open(output_filepath, "r", encoding="utf-8") as f:
            html_content = f.read()

        # Generate AI Insight Data
        if insights is not None:
            ai_insights = self._normalize_insights(insights, G, themes, responses, tau_value)
        else:
            ai_insights = self.generate_ai_insights(G, themes, responses, tau=tau_value)

        # Bangun Legend HTML & Dashboard Markup
        legend_html = self._build_legend(cluster_ids, clusters)
        markup = self._build_dashboard_markup(
            tau=tau_value,
            n_themes=theme_count,
            n_responses=total_responses,
            total_co_edges=total_co_edges_count,
            legend_html=legend_html,
            ai_insights=ai_insights,
            meta=meta or {},
        )
        html_content = self._insert_before_body(html_content, markup)

        # Injeksi JavaScript interaktif
        payload = {
            "nodes": nodes_payload,
            "tau": tau_value,
            "root_id": ROOT_ID,
            "total_responses": total_responses,
            "total_co_edges": total_co_edges_count,
            "ai_insights": ai_insights,
        }
        html_content = self.inject_javascript(html_content, payload)

        with open(output_filepath, "w", encoding="utf-8") as f:
            f.write(html_content)

        return os.path.abspath(output_filepath)

    def show_inline(
        self,
        graph: nx.Graph,
        themes: Optional[Dict[str, Any]] = None,
        responses: Optional[Sequence[Any]] = None,
        output_filepath: str = "mindmap_output.html",
        height: Optional[str] = None,
        title: Optional[str] = None,
        tau: Optional[float] = None,
        meta: Optional[Dict[str, Any]] = None,
        insights: Optional[Dict[str, Any]] = None,
    ):
        path = self.render(
            graph=graph,
            themes=themes,
            responses=responses,
            output_filepath=output_filepath,
            notebook=True,
            title=title,
            tau=tau,
            meta=meta,
            insights=insights,
        )
        if not HAS_IPYTHON or HTML is None:
            return path

        with open(path, "r", encoding="utf-8") as f:
            raw_html = f.read()

        canvas_h = height or self.height
        escaped_html = html_lib.escape(raw_html)
        iframe_snippet = (
            f'<iframe srcdoc="{escaped_html}" '
            f'style="width:100%; height:{canvas_h}; border:1px solid #dce4ec; '
            f'border-radius:12px; box-shadow:0 4px 18px rgba(31,56,100,0.06);"></iframe>'
        )
        return HTML(iframe_snippet)

    def add_root_node(self, graph: nx.Graph, title: Optional[str] = None) -> nx.Graph:
        G = graph
        if ROOT_ID in G.nodes:
            return G

        G.add_node(
            ROOT_ID,
            label=title or G.graph.get("title") or "Hasil Analisis Survei",
            description="Pusat Topik Hasil Analisis Survei",
            subthemes=[],
            response_count=int(G.graph.get("n_responses", 0) or 0),
            associated_response_ids=[],
            node_type="root",
            cluster=None,
        )

        for node in list(G.nodes):
            if node == ROOT_ID:
                continue
            G.add_edge(ROOT_ID, node, weight=1.0, edge_type="hierarchical")

        return G

    def assign_clusters(self, graph: nx.Graph) -> Dict[Any, Optional[int]]:
        clusters: Dict[Any, Optional[int]] = {}
        co_edges = [
            (u, v) for u, v, data in graph.edges(data=True)
            if data.get("edge_type", "cooccurrence") == "cooccurrence"
        ]
        co_graph = graph.edge_subgraph(co_edges)

        if co_graph.number_of_nodes() > 0 and co_graph.number_of_edges() > 0:
            try:
                communities = nx.community.greedy_modularity_communities(
                    co_graph, weight="weight"
                )
                for idx, community in enumerate(communities):
                    for node in community:
                        clusters[node] = idx
            except Exception:
                clusters = {}

        next_index = max(clusters.values()) + 1 if clusters else 0
        for node in graph.nodes:
            if graph.nodes[node].get("node_type") == "root":
                clusters[node] = None
                continue
            if node not in clusters:
                clusters[node] = next_index
                next_index += 1

        for node, cluster in clusters.items():
            if node in graph.nodes:
                graph.nodes[node]["cluster"] = cluster

        return clusters

    def _normalize_insights(
        self,
        insights: Dict[str, Any],
        graph: nx.Graph,
        themes_data: Optional[Dict[str, Any]],
        responses: Optional[Sequence[Any]],
        tau: float,
    ) -> Dict[str, Any]:
        """Menyamakan skema kamus dari InsightGenerator maupun fallback rule-based."""
        if "executive_summary" in insights:
            return insights
        fakta = insights.get("fakta") or {}
        all_co = graph.graph.get("all_cooccurrence_edges", [])
        active_co = sum(1 for e in all_co if len(e) > 2 and e[2] >= tau)
        theme_nodes = [n for n, d in graph.nodes(data=True) if d.get("node_type") != "root"]
        return {
            "executive_summary": str(insights.get("ringkasan_eksekutif") or ""),
            "relational_patterns": str(insights.get("pola_relasional") or ""),
            "recommendations": list(insights.get("rekomendasi") or []),
            "total_responses": int(fakta.get("total_tanggapan") or graph.graph.get("n_responses", len(responses or [])) or 0),
            "total_themes": int(fakta.get("total_tema") or len(theme_nodes)),
            "active_edges": active_co,
            "tau": float(fakta.get("tau") if fakta.get("tau") is not None else tau),
        }

    def generate_ai_insights(
        self,
        graph: nx.Graph,
        themes_data: Optional[Dict[str, Any]] = None,
        responses: Optional[Sequence[Any]] = None,
        tau: float = 0.15,
    ) -> Dict[str, Any]:
        """Menghasilkan sintesis wawasan AI otomatis dari topologi graf dan tema."""
        theme_nodes = [
            (n, d) for n, d in graph.nodes(data=True)
            if d.get("node_type") != "root"
        ]
        total_responses = int(graph.graph.get("n_responses", len(responses or [])) or 1)
        total_themes = len(theme_nodes)

        # Sort tema berdasarkan frekuensi respons
        theme_nodes.sort(key=lambda x: x[1].get("response_count", 0), reverse=True)
        top_theme = theme_nodes[0][1] if theme_nodes else {}
        top_name = top_theme.get("label", "Tema Utama")
        top_count = top_theme.get("response_count", 0)
        top_pct = round((top_count / max(1, total_responses)) * 100, 1)

        second_theme = theme_nodes[1][1] if len(theme_nodes) > 1 else {}
        second_name = second_theme.get("label", "")
        second_count = second_theme.get("response_count", 0)
        second_pct = round((second_count / max(1, total_responses)) * 100, 1)

        # Cari relasi co-occurrence terkuat
        all_co = graph.graph.get("all_cooccurrence_edges", [])
        strongest_pair = None
        if all_co:
            sorted_co = sorted(all_co, key=lambda x: x[2], reverse=True)
            strongest_pair = sorted_co[0]

        # Cari tema yang berdiri sendiri pada tau saat ini
        active_co_count = sum(1 for e in all_co if e[2] >= tau)

        # Sintesis Wawasan
        exec_summary = (
            f"Berdasarkan analisis kualitatif terhadap {total_responses} respons survei, "
            f"teridentifikasi {total_themes} tema utama yang merefleksikan aspirasi responden. "
            f"Isu paling dominan berpusat pada tema '{top_name}' yang disuarakan oleh "
            f"{top_count} responden ({top_pct}% dari keseluruhan data)"
        )
        if second_name:
            exec_summary += (
                f", serta diikuti oleh tema '{second_name}' dengan {second_count} respons ({second_pct}%)."
            )
        else:
            exec_summary += "."

        relational_patterns = ""
        u_name = ""
        v_name = ""
        if strongest_pair:
            u_name = graph.nodes[strongest_pair[0]].get("label", str(strongest_pair[0]))
            v_name = graph.nodes[strongest_pair[1]].get("label", str(strongest_pair[1]))
            j_score = strongest_pair[2]
            co_cnt = strongest_pair[3]
            relational_patterns = (
                f"Keterkaitan tematik paling signifikan terjadi antara '{u_name}' dan '{v_name}' "
                f"dengan indeks kemiripan Jaccard J = {j_score:.2f} (disebutkan secara bersamaan oleh {co_cnt} responden). "
                f"Pola ini mengindikasikan bahwa responden yang menyoroti {u_name} memiliki kecenderungan tinggi "
                f"untuk turut mengaitkannya dengan persoalan {v_name}."
            )
        else:
            relational_patterns = "Sebagian besar tema tersebar secara independen dengan asosiasi antar-tema yang relatif moderat."

        recommendations = [
            f"Prioritaskan penanganan pada pilar '{top_name}' sebagai area fokus intervensi utama.",
        ]
        if strongest_pair:
            recommendations.append(
                f"Terapkan pendekatan integratif yang menautkan kebijakan antara '{u_name}' dan '{v_name}'."
            )
        if second_name:
            recommendations.append(
                f"Pantau secara berkala aspirasi sekunder pada klaster '{second_name}' guna mencegah eskalasi keluhan."
            )

        return {
            "executive_summary": exec_summary,
            "relational_patterns": relational_patterns,
            "recommendations": recommendations,
            "total_responses": total_responses,
            "total_themes": total_themes,
            "active_edges": active_co_count,
            "tau": tau,
        }

    # ------------------------------------------------------------------ #
    # Helper & Markup Generator                                          #
    # ------------------------------------------------------------------ #
    def _build_dashboard_markup(
        self,
        tau: float,
        n_themes: int,
        n_responses: int,
        total_co_edges: int,
        legend_html: str,
        ai_insights: Dict[str, Any],
        meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        meta = meta or {}
        tau_text = f"{tau:.2f}"

        recs_html = "".join(f"<li>{html_lib.escape(r)}</li>" for r in ai_insights.get("recommendations", []))

        return f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Segoe+UI:wght@400;500;600;700&display=swap');

            html, body {{
                margin: 0 !important; padding: 0 !important;
                width: 100%; height: 100%;
                background-color: #f8fafc;
                font-family: 'Segoe UI', Calibri, -apple-system, sans-serif;
                color: #0f172a;
                overflow: hidden;
            }}

            /* Pyvis membungkus kanvas dalam <div class="card"> (Bootstrap) yang
               tingginya "auto"; akibatnya tinggi persen pada #mynetwork runtuh
               menjadi sangat kecil. Paksa pembungkus dan kanvas mengisi jendela. */
            body > center, body > h1 {{ display: none !important; }}
            .card {{
                position: fixed !important; top: 0; left: 0; right: 0; bottom: 0;
                width: 100vw !important; height: 100vh !important;
                margin: 0 !important; padding: 0 !important;
                border: none !important; border-radius: 0 !important;
                background: transparent !important;
            }}
            #mynetwork {{
                position: absolute !important; top: 0; left: 0;
                width: 100% !important; height: 100% !important;
                min-height: 0 !important; padding: 0 !important; margin: 0 !important;
                border: none !important;
                background-color: #f8fafc;
                background-image: radial-gradient(circle, #e2e8f0 1.2px, transparent 1.2px);
                background-size: 24px 24px;
            }}

            /* ---------- Kartu Slider Ambang Batas (Gambar 3.8) ---------- */
            .tm-slider-card {{
                position: fixed; top: 20px; left: 20px; z-index: 1000;
                width: 275px; background: #ffffff;
                border: 1px solid #dce4ec; border-radius: 12px;
                box-shadow: 0 4px 18px rgba(31, 56, 100, 0.08);
                padding: 16px 18px;
            }}
            .tm-slider-header {{
                display: flex; justify-content: space-between; align-items: baseline;
                margin-bottom: 2px;
            }}
            .tm-slider-title {{
                font-size: 13.5px; font-weight: 700; color: #1e3a5f;
            }}
            .tm-slider-val {{
                font-size: 18px; font-weight: 700; color: #1e40af;
            }}
            .tm-slider-sub {{
                font-size: 11px; color: #64748b; margin-bottom: 8px;
            }}
            .tm-range-slider {{
                width: 100%; height: 6px; background: #e2e8f0; border-radius: 4px;
                outline: none; -webkit-appearance: none; margin: 6px 0 12px 0; cursor: pointer;
            }}
            .tm-range-slider::-webkit-slider-thumb {{
                -webkit-appearance: none; width: 18px; height: 18px;
                background: #2563eb; border-radius: 50%; cursor: pointer;
                border: 2px solid #ffffff; box-shadow: 0 1px 4px rgba(0,0,0,0.25);
            }}
            .tm-card-info {{
                font-size: 11.5px; color: #475569; margin-bottom: 4px; line-height: 1.4;
            }}
            .tm-card-info b {{ color: #0f172a; }}
            .tm-checkbox-label {{
                display: flex; align-items: center; gap: 8px; font-size: 12px;
                font-weight: 600; color: #1e293b; margin: 10px 0 12px 0; cursor: pointer;
            }}
            .tm-checkbox-label input {{ cursor: pointer; accent-color: #2563eb; width: 15px; height: 15px; }}
            .tm-btn-primary {{
                width: 100%; background: #ffffff; border: 1.5px solid #2563eb;
                color: #1d4ed8; font-size: 12px; font-weight: 600; padding: 7px 12px;
                border-radius: 7px; cursor: pointer; transition: all 0.15s ease;
            }}
            .tm-btn-primary:hover {{
                background: #eff6ff; border-color: #1d4ed8;
            }}
            .tm-card-instructions {{
                font-size: 10.5px; color: #64748b; line-height: 1.4;
                margin-top: 10px; border-top: 1px solid #f1f5f9; padding-top: 8px;
            }}

            /* ---------- Panel Legenda Visual (Gambar 3.8) ---------- */
            .tm-legend-card {{
                position: fixed; bottom: 20px; left: 20px; z-index: 1000;
                background: #ffffff; border: 1px solid #dce4ec; border-radius: 10px;
                box-shadow: 0 4px 18px rgba(31, 56, 100, 0.08);
                padding: 11px 15px; font-size: 11px; color: #334155;
                display: flex; flex-direction: column; gap: 6px;
            }}
            .tm-legend-item {{ display: flex; align-items: center; gap: 9px; }}

            /* ---------- Tombol & Panel Wawasan AI (Top-Right) ---------- */
            .tm-ai-btn {{
                position: fixed; top: 20px; right: 20px; z-index: 1000;
                background: #1e3a5f; color: #ffffff; border: none; padding: 9px 18px;
                border-radius: 20px; font-weight: 600; font-size: 12.5px; cursor: pointer;
                box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
                display: flex; align-items: center; gap: 8px;
                transition: transform 0.15s, box-shadow 0.15s;
            }}
            .tm-ai-btn:hover {{
                background: #16324f; box-shadow: 0 6px 18px rgba(37, 99, 235, 0.45);
            }}

            .tm-ai-panel {{
                display: none; position: fixed; top: 68px; right: 20px;
                width: 380px; max-height: calc(100vh - 90px); overflow-y: auto;
                background: #ffffff; border: 1px solid #dce4ec; border-radius: 14px;
                box-shadow: 0 10px 32px rgba(15, 23, 42, 0.16); z-index: 1000;
                padding: 18px 20px; animation: tmSlideInRight 0.2s cubic-bezier(0.16, 1, 0.3, 1);
            }}
            @keyframes tmSlideInRight {{
                from {{ transform: translateX(20px); opacity: 0; }}
                to {{ transform: translateX(0); opacity: 1; }}
            }}
            .tm-ai-header {{
                display: flex; justify-content: space-between; align-items: flex-start;
                border-bottom: 1px solid #f1f5f9; padding-bottom: 10px; margin-bottom: 12px;
            }}
            .tm-ai-title {{
                font-size: 14.5px; font-weight: 700; color: #0f172a;
                margin-bottom: 2px;
            }}
            .tm-ai-subtitle {{ font-size: 11px; color: #64748b; }}
            .tm-ai-close {{
                font-size: 13px; font-weight: 600; color: #94a3b8; cursor: pointer;
                line-height: 1; transition: color 0.15s;
            }}
            .tm-ai-close:hover {{ color: #1e293b; }}
            .tm-ai-section {{ margin-bottom: 13px; }}
            .tm-ai-sec-title {{
                font-size: 11px; font-weight: 700; color: #1e3a8a;
                text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 5px;
            }}
            .tm-ai-sec-body {{
                font-size: 12px; color: #334155; line-height: 1.55;
                background: #f8fafc; padding: 9px 12px; border-radius: 8px;
                border: 1px solid #e2e8f0;
            }}
            .tm-ai-sec-body ul {{ margin: 0; padding-left: 18px; }}
            .tm-ai-sec-body li {{ margin-bottom: 4px; }}

            /* ---------- Jendela Modal Detail Tema (Gambar 3.9) ---------- */
            .tm-modal {{
                display: none; position: fixed; z-index: 2000; left: 0; top: 0;
                width: 100%; height: 100%; overflow: auto;
                background-color: rgba(15, 23, 42, 0.45);
                backdrop-filter: blur(2px);
                animation: tmFadeIn 0.15s ease;
            }}
            @keyframes tmFadeIn {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}

            .tm-modal-content {{
                background: #ffffff; color: #0f172a; margin: 4% auto;
                border: 1px solid #dce4ec; border-radius: 14px;
                width: 92%; max-width: 660px; overflow: hidden;
                box-shadow: 0 20px 48px -10px rgba(15, 23, 42, 0.35);
                padding: 24px 28px; font-family: 'Segoe UI', Calibri, sans-serif;
            }}
            .tm-modal-top {{
                display: flex; justify-content: space-between; align-items: flex-start;
                margin-bottom: 16px;
            }}
            .tm-modal-title-row {{
                display: flex; align-items: center; gap: 10px;
            }}
            .tm-modal-cluster-dot {{
                width: 14px; height: 14px; border-radius: 50%; display: inline-block;
            }}
            .tm-modal-title {{
                font-size: 20px; font-weight: 700; color: #0f172a; margin: 0;
            }}
            .tm-modal-sub {{
                font-size: 12px; color: #64748b; margin-top: 4px;
            }}
            .tm-modal-close {{
                color: #64748b; font-size: 14px; font-weight: 600; cursor: pointer;
                line-height: 1; transition: color 0.15s ease;
            }}
            .tm-modal-close:hover {{ color: #0f172a; }}

            .tm-sec-label {{
                font-size: 11px; font-weight: 700; text-transform: uppercase;
                color: #475569; letter-spacing: 0.5px; margin: 16px 0 6px 0;
            }}
            .tm-modal-desc-text {{
                font-size: 13.5px; color: #1e293b; line-height: 1.5; margin: 0 0 12px 0;
            }}
            .tm-pills-row {{
                display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 14px;
            }}
            .tm-pill-badge {{
                background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1;
                border-radius: 9999px; padding: 3px 12px; font-size: 12px; font-weight: 500;
            }}

            .tm-conns-table {{
                width: 100%; border-collapse: collapse; margin-bottom: 14px;
            }}
            .tm-conn-row {{
                display: flex; justify-content: space-between; align-items: center;
                padding: 5px 0; font-size: 12.5px; border-bottom: 1px solid #f1f5f9;
            }}
            .tm-conn-name {{ color: #1e293b; font-weight: 500; }}
            .tm-conn-val {{ color: #0f172a; font-weight: 600; font-family: monospace; font-size: 12px; }}
            .tm-conn-muted {{ color: #94a3b8 !important; }}
            .tm-conn-muted .tm-conn-name {{ color: #64748b; }}
            .tm-conn-muted .tm-conn-val {{ color: #94a3b8; font-weight: 400; }}

            .tm-quotes-list {{
                display: flex; flex-direction: column; gap: 8px; margin-bottom: 12px;
                max-height: 240px; overflow-y: auto; padding-right: 4px;
            }}
            .tm-quote-card {{
                background: #f8fafc; border: 1px solid #e2e8f0; border-left: 4px solid #2563eb;
                border-radius: 7px; padding: 9px 12px; font-size: 12.5px; color: #1e293b;
                line-height: 1.45; display: flex; align-items: flex-start; gap: 8px;
            }}
            .tm-quote-badge {{
                background: #1e3a8a; color: #ffffff; font-size: 10.5px; font-weight: 700;
                padding: 2px 7px; border-radius: 4px; flex-shrink: 0; margin-top: 1px;
            }}
            .tm-quote-text {{ flex-grow: 1; }}

            .tm-btn-more {{
                background: #ffffff; border: 1px solid #cbd5e1; color: #2563eb;
                font-size: 12px; font-weight: 600; padding: 6px 14px; border-radius: 7px;
                cursor: pointer; margin-bottom: 12px; display: inline-block;
            }}
            .tm-btn-more:hover {{ background: #f8fafc; }}

            .tm-disclaimer-box {{
                background: #fffbeb; border: 1px solid #fde68a; border-radius: 7px;
                padding: 9px 13px; font-size: 11px; color: #92400e; line-height: 1.4;
                margin-top: 6px;
            }}
        </style>

        <!-- Kartu Slider Ambang Batas (Gambar 3.8) -->
        <div class="tm-slider-card">
            <div class="tm-slider-header">
                <span class="tm-slider-title">Ambang co-occurrence (&tau;)</span>
                <span class="tm-slider-val" id="slider-val-disp">{tau_text}</span>
            </div>
            <div class="tm-slider-sub">Sisi hanya tampil jika J(a,b) &ge; &tau;</div>
            <input type="range" id="thresh-slider" class="tm-range-slider"
                   min="0.0" max="0.6" step="0.01" value="{tau:.2f}" />
            <div class="tm-card-info">
                Sisi co-occurrence tampil: <b id="edge-count-live">0</b> dari <b id="edge-count-total">{total_co_edges}</b>
            </div>
            <div class="tm-card-info" id="theme-status-text">Semua tema punya sisi co-occurrence</div>
            <label class="tm-checkbox-label">
                <input type="checkbox" id="chk-show-labels" checked /> Tampilkan nilai J pada sisi
            </label>
            <button id="btn-fit-view" class="tm-btn-primary">Pusatkan tampilan</button>
            <div class="tm-card-instructions">
                Klik simpul untuk melihat deskripsi tema dan kutipan respons asli. Seret untuk memindah, gulir untuk zoom.
            </div>
        </div>

        <!-- Panel Legenda Visual (Gambar 3.8) -->
        <div class="tm-legend-card">
            <div class="tm-legend-item">
                <span>Ukuran simpul &prop; frekuensi tema</span>
            </div>
            <div class="tm-legend-item">
                <span>Tebal sisi &prop; Jaccard J</span>
            </div>
            <div class="tm-legend-item">
                <span>Sisi abu-abu: hierarki akar ke tema</span>
            </div>
            <div class="tm-legend-item">
                {legend_html}
                <span>Warna simpul: klaster tema</span>
            </div>
        </div>

        <!-- Tombol & Panel Wawasan AI (Top-Right) -->
        <button id="aiInsightBtn" class="tm-ai-btn">
            <span>Wawasan Tematik AI</span>
        </button>

        <div id="aiInsightPanel" class="tm-ai-panel">
            <div class="tm-ai-header">
                <div>
                    <div class="tm-ai-title">Wawasan Tematik AI</div>
                    <div class="tm-ai-subtitle">Sintesis cerdas berbasis topologi graf dan tema dominan</div>
                </div>
                <span id="aiInsightClose" class="tm-ai-close">Tutup</span>
            </div>

            <div class="tm-ai-section">
                <div class="tm-ai-sec-title">Ringkasan Eksekutif</div>
                <div class="tm-ai-sec-body">
                    {html_lib.escape(ai_insights.get("executive_summary", ""))}
                </div>
            </div>

            <div class="tm-ai-section">
                <div class="tm-ai-sec-title">Pola Hubungan Kunci</div>
                <div class="tm-ai-sec-body">
                    {html_lib.escape(ai_insights.get("relational_patterns", ""))}
                </div>
            </div>

            <div class="tm-ai-section">
                <div class="tm-ai-sec-title">Rekomendasi Aksi</div>
                <div class="tm-ai-sec-body">
                    <ul>{recs_html}</ul>
                </div>
            </div>

            <div class="tm-ai-section">
                <div class="tm-ai-sec-title">Metrik Graf Inti</div>
                <div class="tm-ai-sec-body">
                    <div>Total Tanggapan: <b>{ai_insights.get("total_responses", 0)} respons</b></div>
                    <div>Tema Utama: <b>{ai_insights.get("total_themes", 0)} tema</b></div>
                    <div>Sisi Aktif (&ge; &tau;): <b id="ai-active-edges">{ai_insights.get("active_edges", 0)} relasi</b></div>
                </div>
            </div>
        </div>

        <!-- Jendela Modal Detail Tema (Gambar 3.9) -->
        <div id="quoteModal" class="tm-modal">
            <div class="tm-modal-content">
                <div class="tm-modal-top">
                    <div>
                        <div class="tm-modal-title-row">
                            <span id="modalClusterDot" class="tm-modal-cluster-dot"></span>
                            <h2 id="modalTitle" class="tm-modal-title">Nama Tema</h2>
                        </div>
                        <div id="modalSubtitle" class="tm-modal-sub">0 dari 0 respons (0%) - ID tema T0</div>
                    </div>
                    <span id="modalCloseBtn" class="tm-modal-close">Tutup</span>
                </div>

                <div class="tm-sec-label">DESKRIPSI TEMA (DARI LLM)</div>
                <p id="modalDesc" class="tm-modal-desc-text"></p>

                <div class="tm-sec-label">SUB-TEMA</div>
                <div id="modalSubthemes" class="tm-pills-row"></div>

                <div class="tm-sec-label">TEMA YANG SERING MUNCUL BERSAMA</div>
                <div id="modalConnections" class="tm-conns-table"></div>

                <div class="tm-sec-label">KUTIPAN RESPONS ASLI</div>
                <div id="modalQuotes" class="tm-quotes-list"></div>
                <button id="modalMoreQuotesBtn" class="tm-btn-more" style="display:none;">Tampilkan semua</button>

                <div class="tm-disclaimer-box">
                    Kutipan diambil dari teks respons asli berdasarkan associated_response_ids, bukan ditulis ulang oleh LLM.
                </div>
            </div>
        </div>
        """

    def inject_javascript(self, html: str, payload: Optional[Dict[str, Any]] = None) -> str:
        data = json.dumps(payload or {}, ensure_ascii=False)
        script = f"""
        <script>
        var tmData = {data};

        document.addEventListener("DOMContentLoaded", function() {{
            var slider = document.getElementById("thresh-slider");
            var disp = document.getElementById("slider-val-disp");
            var chkLabels = document.getElementById("chk-show-labels");
            var btnFit = document.getElementById("btn-fit-view");
            var edgeCountLive = document.getElementById("edge-count-live");
            var themeStatusText = document.getElementById("theme-status-text");
            var aiEdgeCount = document.getElementById("ai-active-edges");

            var modal = document.getElementById("quoteModal");
            var modalCloseBtn = document.getElementById("modalCloseBtn");
            var moreQuotesBtn = document.getElementById("modalMoreQuotesBtn");

            var aiBtn = document.getElementById("aiInsightBtn");
            var aiPanel = document.getElementById("aiInsightPanel");
            var aiClose = document.getElementById("aiInsightClose");

            var currentModalQuotes = [];

            // 1. Slider ambang batas tau (real-time edge pruning)
            function updateEdgesVisibility() {{
                if (typeof edges === 'undefined' || !slider) return;
                var thresh = parseFloat(slider.value);
                if (disp) disp.innerText = thresh.toFixed(2);

                var showLabels = chkLabels ? chkLabels.checked : true;
                var visibleCo = 0;
                var connectedThemes = {{}};

                edges.get().forEach(function(edge) {{
                    var isHierarchical = edge.title && edge.title.indexOf("Hierarkis") !== -1;
                    if (isHierarchical) {{
                        // Sisi hierarkis selalu tampil tanpa label
                        edges.update({{id: edge.id, hidden: false, label: ""}});
                    }} else {{
                        var val = Number(edge.value || 0);
                        var isVisible = val >= thresh;
                        var labelText = (showLabels && isVisible) ? val.toFixed(2) : "";
                        edges.update({{id: edge.id, hidden: !isVisible, label: labelText}});
                        if (isVisible) {{
                            visibleCo += 1;
                            connectedThemes[edge.from] = true;
                            connectedThemes[edge.to] = true;
                        }}
                    }}
                }});

                if (edgeCountLive) edgeCountLive.innerText = visibleCo;
                if (aiEdgeCount) aiEdgeCount.innerText = visibleCo + " relasi";

                // Hitung tema mandiri / tanpa sisi co-occurrence
                var standaloneCount = 0;
                Object.keys(tmData.nodes).forEach(function(nid) {{
                    if (tmData.nodes[nid].node_type === "theme" && !connectedThemes[nid]) {{
                        standaloneCount += 1;
                    }}
                }});

                if (themeStatusText) {{
                    if (standaloneCount === 0) {{
                        themeStatusText.innerText = "Semua tema punya sisi co-occurrence";
                    }} else {{
                        themeStatusText.innerText = standaloneCount + " tema berdiri sendiri";
                    }}
                }}
            }}

            if (slider) slider.addEventListener("input", updateEdgesVisibility);
            if (chkLabels) chkLabels.addEventListener("change", updateEdgesVisibility);

            if (btnFit && typeof network !== 'undefined') {{
                btnFit.addEventListener("click", function() {{
                    network.setSize("100%", "100%");
                    network.fit({{ animation: {{ duration: 500, easingFunction: "easeInOutQuad" }} }});
                }});
            }}

            // 2. AI Insight Panel Toggle
            if (aiBtn && aiPanel) {{
                aiBtn.addEventListener("click", function() {{
                    var isShown = aiPanel.style.display === "block";
                    aiPanel.style.display = isShown ? "none" : "block";
                }});
            }}
            if (aiClose && aiPanel) {{
                aiClose.addEventListener("click", function() {{
                    aiPanel.style.display = "none";
                }});
            }}

            // 3. Jendela Modal Detail Tema (Gambar 3.9)
            if (typeof network !== 'undefined') {{
                network.on("click", function(params) {{
                    if (!params.nodes || params.nodes.length === 0) return;
                    var nodeId = params.nodes[0];
                    if (nodeId === tmData.root_id) return; // Klik simpul akar tidak membuka modal

                    var data = tmData.nodes[nodeId];
                    if (!data) return;

                    var thresh = slider ? parseFloat(slider.value) : tmData.tau;

                    document.getElementById("modalClusterDot").style.background = data.color || "#2563eb";
                    document.getElementById("modalTitle").innerText = data.label;
                    document.getElementById("modalSubtitle").innerText =
                        data.response_count + " dari " + data.total_responses + " respons (" +
                        data.percentage + "%) · ID tema " + data.id;

                    document.getElementById("modalDesc").innerText =
                        data.description || "Porsi praktikum, studi kasus, dan proyek berbasis masalah nyata.";

                    // Sub-tema (penomoran T1a, T1b, T1c, ...)
                    var subDiv = document.getElementById("modalSubthemes");
                    subDiv.innerHTML = "";
                    if (data.subthemes && data.subthemes.length > 0) {{
                        var letters = "abcdefghijklmnopqrstuvwxyz";
                        data.subthemes.forEach(function(st, idx) {{
                            var span = document.createElement("span");
                            span.className = "tm-pill-badge";
                            var suffix = idx < letters.length ? letters[idx] : ("_" + (idx + 1));
                            var code = (data.id || "") + suffix;
                            var alreadyCoded = /^T\\d+[a-z]+\\b/i.test(String(st));
                            span.innerText = alreadyCoded ? st : (code + " " + st);
                            subDiv.appendChild(span);
                        }});
                    }} else {{
                        subDiv.innerHTML = "<span style='color:#94a3b8; font-size:12px;'>Tidak ada sub-tema khusus.</span>";
                    }}

                    // Tema yang sering muncul bersama
                    var connDiv = document.getElementById("modalConnections");
                    connDiv.innerHTML = "";
                    var conns = data.connections || [];
                    if (conns.length > 0) {{
                        conns.forEach(function(c) {{
                            var row = document.createElement("div");
                            var isAbove = Number(c.weight) >= thresh;
                            row.className = "tm-conn-row" + (isAbove ? "" : " tm-conn-muted");

                            var labelText = c.target_name || (tmData.nodes[c.target] ? tmData.nodes[c.target].label : c.target);
                            var valText = "J = " + Number(c.weight).toFixed(2) + ", " + (c.count || "-") + " bersama";
                            if (!isAbove) {{
                                valText += " (di bawah &tau;)";
                            }}

                            row.innerHTML = "<span class='tm-conn-name'>" + labelText + "</span>" +
                                            "<span class='tm-conn-val'>" + valText + "</span>";
                            connDiv.appendChild(row);
                        }});
                    }} else {{
                        connDiv.innerHTML = "<div style='color:#94a3b8; font-size:12px; padding:4px 0;'>Tidak ada relasi kemunculan bersama terdeteksi.</div>";
                    }}

                    // Kutipan Respons Asli
                    currentModalQuotes = data.quotes || [];
                    renderQuotesList(false);

                    modal.style.display = "block";
                }});
            }}

            function renderQuotesList(showAll) {{
                var quotesDiv = document.getElementById("modalQuotes");
                quotesDiv.innerHTML = "";
                var limit = showAll ? currentModalQuotes.length : Math.min(5, currentModalQuotes.length);

                for (var i = 0; i < limit; i++) {{
                    var q = currentModalQuotes[i];
                    var card = document.createElement("div");
                    card.className = "tm-quote-card";
                    card.innerHTML = "<span class='tm-quote-badge'>R" + q.id + "</span>" +
                                     "<span class='tm-quote-text'>" + q.text + "</span>";
                    quotesDiv.appendChild(card);
                }}

                if (moreQuotesBtn) {{
                    if (!showAll && currentModalQuotes.length > 5) {{
                        moreQuotesBtn.style.display = "inline-block";
                        moreQuotesBtn.innerText = "Tampilkan semua (" + currentModalQuotes.length + ")";
                    }} else {{
                        moreQuotesBtn.style.display = "none";
                    }}
                }}
            }}

            if (moreQuotesBtn) {{
                moreQuotesBtn.addEventListener("click", function() {{
                    renderQuotesList(true);
                }});
            }}

            if (modalCloseBtn && modal) {{
                modalCloseBtn.addEventListener("click", function() {{
                    modal.style.display = "none";
                }});
            }}
            window.addEventListener("click", function(e) {{
                if (e.target === modal) modal.style.display = "none";
            }});

            // 4. Ukuran kanvas: sesuaikan dengan jendela lalu pas-kan graf ke layar
            function fitCanvas() {{
                if (typeof network === 'undefined') return;
                network.setSize("100%", "100%");
                network.redraw();
                network.fit({{ animation: false }});
            }}
            if (typeof network !== 'undefined') {{
                network.once("stabilized", fitCanvas);
                network.once("stabilizationIterationsDone", fitCanvas);
                window.addEventListener("resize", fitCanvas);
                setTimeout(fitCanvas, 300);
                setTimeout(fitCanvas, 1200);
            }}

            // Jalankan inisialisasi awal
            setTimeout(updateEdgesVisibility, 200);
        }});
        </script>
        """

        if "</body>" in html:
            return html.replace("</body>", f"{script}\n</body>")
        return html + script

    def _insert_before_body(self, html: str, snippet: str) -> str:
        marker = '<div id="mynetwork"'
        if marker in html:
            return html.replace(marker, f"{snippet}\n{marker}")
        if "<body>" in html:
            return html.replace("<body>", f"<body>\n{snippet}")
        return snippet + html

    def _build_response_index(self, responses: Optional[Sequence[Any]]) -> Dict[int, Dict[str, Any]]:
        index: Dict[int, Dict[str, Any]] = {}
        if not responses:
            return index

        for pos, item in enumerate(responses):
            if isinstance(item, dict):
                rid = int(item.get("id", item.get("row_index", pos)))
                index[rid] = {
                    "id": rid,
                    "row_index": item.get("row_index", pos),
                    "text": str(item.get("text", "")),
                }
            else:
                index[pos] = {
                    "id": pos,
                    "row_index": pos,
                    "text": str(item),
                }
        return index

    def _theme_connections(self, graph: nx.Graph, node_id: Any) -> List[Dict[str, Any]]:
        conns: List[Dict[str, Any]] = []
        for u, v, data in graph.edges(data=True, nbunch=node_id):
            if data.get("edge_type", "cooccurrence") != "cooccurrence":
                continue
            other = v if u == node_id else u
            w = float(data.get("weight", 0.0))
            conns.append({
                "target": str(other),
                "target_name": graph.nodes[other].get("label", str(other)),
                "weight": w,
                "count": 1,
            })
        return conns

    def _build_tooltip(
        self,
        label: str,
        description: str,
        subthemes: List[str],
        count: int,
        total: int,
        node_id: Optional[str] = None,
    ) -> str:
        safe_lbl = html_lib.escape(str(label))
        safe_desc = html_lib.escape(str(description))
        pct = round((count / max(1, total)) * 100, 1)
        if subthemes:
            formatted_subs = []
            for idx, st in enumerate(subthemes):
                st_str = str(st)
                if node_id and not re.match(r"^T\d+[a-z]+\b", st_str, flags=re.IGNORECASE):
                    suffix = chr(97 + idx) if idx < 26 else f"_{idx + 1}"
                    formatted_subs.append(f"{node_id}{suffix} {st_str}")
                else:
                    formatted_subs.append(st_str)
            sub_str = html_lib.escape(", ".join(formatted_subs))
        else:
            sub_str = "-"
        return (
            f"<div style='font-family:Segoe UI,sans-serif; padding:5px; max-width:260px;'>"
            f"<b style='color:#1e3a8a; font-size:13px;'>{safe_lbl}</b><br/>"
            f"<span style='color:#64748b; font-size:11px;'>{count} respons ({pct}%)</span><br/>"
            f"<p style='color:#334155; font-size:11.5px; margin:4px 0;'>{safe_desc}</p>"
            f"<span style='color:#475569; font-size:10.5px;'><b>Sub-tema:</b> {sub_str}</span>"
            f"</div>"
        )

    def _hex_to_rgba(self, hex_code: str, alpha: float) -> str:
        hex_code = hex_code.lstrip("#")
        if len(hex_code) == 6:
            r = int(hex_code[0:2], 16)
            g = int(hex_code[2:4], 16)
            b = int(hex_code[4:6], 16)
            return f"rgba({r}, {g}, {b}, {alpha})"
        return f"rgba(37, 99, 235, {alpha})"

    def _wrap_text(self, text: str, max_width: int = 18) -> str:
        words = text.split(" ")
        lines = []
        curr = []
        curr_len = 0
        for w in words:
            if "\n" in w:
                parts = w.split("\n")
                curr.append(parts[0])
                lines.append(" ".join(curr))
                curr = [parts[1]]
                curr_len = len(parts[1])
                continue
            if curr_len + len(w) + 1 > max_width and curr:
                lines.append(" ".join(curr))
                curr = [w]
                curr_len = len(w)
            else:
                curr.append(w)
                curr_len += len(w) + 1
        if curr:
            lines.append(" ".join(curr))
        return "\n".join(lines)

    def _build_legend(self, cluster_ids: List[int], clusters: Dict[Any, Optional[int]]) -> str:
        dots = []
        for idx in cluster_ids[:4]:
            c = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]["background"]
            dots.append(f"<span style='display:inline-block;width:10px;height:10px;border-radius:50%;background:{c};margin-right:6px;'></span>")
        return " ".join(dots) if dots else "<span style='display:inline-block;width:10px;height:10px;border-radius:50%;background:#2563eb;margin-right:6px;'></span>"
