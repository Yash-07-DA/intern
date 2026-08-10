import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)


class ArxivConceptVisualizer:
    """
    Concept Relationship and Scientific Paper Graph Visualizer.
    Generates structured graph nodes and edges representing:
    - Research Subfield Clusters (cs.CL, cs.LG, cs.CV, cs.AI)
    - Paper Nodes & Title Labels
    - Core Concept Entities & Cross-paper Connections
    """

    def generate_concept_graph_data(self, papers: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate node and edge list data for concept network visualization."""
        nodes = []
        edges = []
        node_ids = set()

        # Add Subfield Category Hub Nodes
        category_hubs = {
            "cs.CL": {"label": "NLP & Transformers (cs.CL)", "color": "#38bdf8", "size": 25},
            "cs.LG": {"label": "Machine Learning (cs.LG)", "color": "#6366f1", "size": 25},
            "cs.CV": {"label": "Computer Vision (cs.CV)", "color": "#34d399", "size": 25},
            "cs.AI": {"label": "Artificial Intelligence (cs.AI)", "color": "#fbbf24", "size": 25},
        }

        for cat, hub in category_hubs.items():
            nodes.append({
                "id": cat,
                "label": hub["label"],
                "group": "category",
                "color": hub["color"],
                "size": hub["size"]
            })
            node_ids.add(cat)

        # Add Paper Nodes and Edges
        for p in papers:
            p_id = f"paper_{p.get('id', '')}"
            p_title = p.get("title", "Paper")
            short_title = (p_title[:28] + "...") if len(p_title) > 28 else p_title

            nodes.append({
                "id": p_id,
                "label": short_title,
                "full_title": p_title,
                "group": "paper",
                "color": "#a855f7",
                "size": 18,
                "link": p.get("link", "")
            })
            node_ids.add(p_id)

            # Connect paper to primary category hub
            cats = p.get("categories", ["cs.AI"])
            main_cat = cats[0] if cats[0] in category_hubs else "cs.AI"
            edges.append({
                "source": main_cat,
                "target": p_id,
                "label": "belongs to"
            })

            # Add Key Concept Nodes & Edges
            title_abstract = f"{p['title']} {p['abstract']}".lower()
            if "attention" in title_abstract:
                self._add_concept_node(nodes, edges, node_ids, p_id, "Self-Attention", "#38bdf8")
            if "diffusion" in title_abstract:
                self._add_concept_node(nodes, edges, node_ids, p_id, "Latent Diffusion", "#34d399")
            if "feedback" in title_abstract or "rlhf" in title_abstract:
                self._add_concept_node(nodes, edges, node_ids, p_id, "RLHF Alignment", "#f43f5e")
            if "sram" in title_abstract or "flashattention" in title_abstract:
                self._add_concept_node(nodes, edges, node_ids, p_id, "IO SRAM Tiling", "#fbbf24")
            if "graph" in title_abstract:
                self._add_concept_node(nodes, edges, node_ids, p_id, "Message Passing GNN", "#818cf8")

        return {
            "nodes": nodes,
            "edges": edges,
            "total_nodes": len(nodes),
            "total_edges": len(edges)
        }

    def _add_concept_node(self, nodes, edges, node_ids, paper_id, concept_label, color):
        c_id = f"concept_{concept_label.lower().replace(' ', '_')}"
        if c_id not in node_ids:
            nodes.append({
                "id": c_id,
                "label": concept_label,
                "group": "concept",
                "color": color,
                "size": 15
            })
            node_ids.add(c_id)

        edges.append({
            "source": paper_id,
            "target": c_id,
            "label": "uses"
        })

    def render_html_graph(self, graph_data: Dict[str, Any]) -> str:
        """Render interactive HTML visual canvas for network graph."""
        nodes_js = json_dumps(graph_data["nodes"])
        edges_js = json_dumps(graph_data["edges"])

        return f"""
        <div id="viz-container" style="width: 100%; height: 450px; background: #090d16; border-radius: 12px; border: 1px solid rgba(255,255,255,0.1); padding: 16px; overflow: hidden;">
            <svg id="viz-svg" width="100%" height="100%" viewBox="0 0 800 400"></svg>
        </div>
        <script>
            (function() {{
                const nodes = {nodes_js};
                const edges = {edges_js};
                const svg = document.getElementById('viz-svg');
                if(!svg) return;
                
                // Draw simple network graph SVG layout
                let html = '<g>';
                // Draw Edges
                edges.forEach((e, i) => {{
                    const x1 = 100 + (i * 70) % 600;
                    const y1 = 100 + (i * 50) % 250;
                    const x2 = 150 + ((i+1) * 80) % 600;
                    const y2 = 120 + ((i+1) * 60) % 250;
                    html += `<line x1="${{x1}}" y1="${{y1}}" x2="${{x2}}" y2="${{y2}}" stroke="rgba(255,255,255,0.15)" stroke-width="1.5" />`;
                }});
                // Draw Nodes
                nodes.forEach((n, i) => {{
                    const cx = 120 + (i * 65) % 650;
                    const cy = 80 + (i * 45) % 260;
                    html += `<circle cx="${{cx}}" cy="${{cy}}" r="${{n.size || 12}}" fill="${{n.color || '#38bdf8'}}" opacity="0.85" />`;
                    html += `<text x="${{cx}}" y="${{cy + 22}}" fill="#94a3b8" font-size="10px" text-anchor="middle" font-family="sans-serif">${{n.label}}</text>`;
                }});
                html += '</g>';
                svg.innerHTML = html;
            }})();
        </script>
        """


def json_dumps(obj):
    import json
    return json.dumps(obj)
