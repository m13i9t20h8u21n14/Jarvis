"""
Auto-generate college_graph.json and college_destinations.json from college.osm,
check Vosk OOV tokens and alias collisions, and print campus map diagnostics.
"""

import json
import os
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from route_optimizer import (
    GEOFENCE_CLIP_BUFFER_M,
    GEOFENCE_START_SHRINK_M,
    GEOFENCE_STOP_EXPAND_M,
    RouteOptimizer,
)


CURATED_COLLEGE_OVERRIDES = {
    "Glolden Jublie Building": {
        "spoken_name": "Golden Jubilee Building",
        "aliases": ["golden jubilee building", "golden jubilee", "jubilee building", "glolden jublie building"],
    },
    "Bio Technology Block": {
        "spoken_name": "Bio Technology Block",
        "aliases": ["bio technology block", "biotech block", "biotech", "bio technology"],
    },
    "Administration Block": {
        "spoken_name": "Administration Block",
        "aliases": ["administration block", "admin block", "administration", "principal office", "office"],
    },
    "Computer Science Building": {
        "spoken_name": "Computer Science Building",
        "aliases": ["computer science building", "computer science", "cs block", "cs building"],
    },
    "Sri Shivakumara Swamiji Stadium": {
        "spoken_name": "Stadium",
        "aliases": ["stadium", "college stadium", "sports ground", "sri shivakumara swamiji stadium"],
    },
    "Birla Auditorium": {
        "spoken_name": "Birla Auditorium",
        "aliases": ["birla auditorium", "auditorium", "seminar hall"],
    },
    "KC Library": {
        "spoken_name": "KC Library",
        "aliases": ["kc library", "library", "college library", "central library"],
    },
    "Chemistry Block": {
        "spoken_name": "Chemistry Block",
        "aliases": ["chemistry block", "chemistry"],
    },
    "Media Centre": {
        "spoken_name": "Media Centre",
        "aliases": ["media centre", "media center", "media"],
    },
    "Civil Block": {
        "spoken_name": "Civil Block",
        "aliases": ["civil block", "civil"],
    },
    "Dept. Of Electronics & Communication": {
        "spoken_name": "Electronics Block",
        "aliases": [
            "electronics block",
            "electronics and communication",
            "ec block",
            "ece block",
            "dept of electronics and communication",
        ],
    },
    "Aminities": {
        "spoken_name": "Amenities Block",
        "aliases": ["amenities block", "amenities", "aminities", "student amenities"],
    },
    "Bio Centre": {
        "spoken_name": "Bio Centre",
        "aliases": ["bio centre", "bio center"],
    },
    "Electrical Block": {
        "spoken_name": "Electrical Block",
        "aliases": ["electrical block", "electrical"],
    },
    "Workshop": {
        "spoken_name": "Workshop",
        "aliases": ["workshop", "mechanical workshop"],
    },
    "Bio Plant": {
        "spoken_name": "Bio Plant",
        "aliases": ["bio plant"],
    },
    "SIT College Canteen": {
        "spoken_name": "College Canteen",
        "aliases": ["college canteen", "sit college canteen", "canteen", "food court"],
    },
    "Health Centre": {
        "spoken_name": "Health Centre",
        "aliases": ["health centre", "health center", "clinic"],
    },
    "Main Gate": {
        "spoken_name": "Main Gate",
        "aliases": ["main gate", "college gate", "gate", "entrance gate"],
    },
}


def _auto_spoken_and_aliases(raw_name):
    if raw_name in CURATED_COLLEGE_OVERRIDES:
        ov = CURATED_COLLEGE_OVERRIDES[raw_name]
        return ov["spoken_name"], list(ov["aliases"])
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", str(raw_name)).strip()
    cleaned = " ".join(cleaned.split())
    return cleaned, [cleaned.lower()] if cleaned else []


def export_graph_json(ro, destinations_list, out_path, osm_name="college.osm"):
    """Export RouteOptimizer's loaded graph, boundary, main_gate, and destinations to JSON."""
    nodes = [
        {"id": str(nid), "lat": float(data["y"]), "lon": float(data["x"])}
        for nid, data in ro.graph.nodes(data=True)
    ]
    edges = []
    for u, v, k, d in ro.graph.edges(keys=True, data=True):
        geom = d.get("geometry")
        if geom is not None:
            coords = [[round(float(lat), 7), round(float(lon), 7)] for lon, lat in geom.coords]
        else:
            coords = [
                [round(float(ro.graph.nodes[u]["y"]), 7), round(float(ro.graph.nodes[u]["x"]), 7)],
                [round(float(ro.graph.nodes[v]["y"]), 7), round(float(ro.graph.nodes[v]["x"]), 7)],
            ]
        hw = d.get("highway")
        if isinstance(hw, list):
            hw = hw[0] if hw else "unclassified"
        edges.append({
            "u": str(u),
            "v": str(v),
            "key": int(k),
            "length_m": round(float(d.get("length", 1.0)), 4),
            "safe_weight": round(float(d.get("safe_weight", d.get("length", 1.0))), 4),
            "road_penalty": float(d.get("road_penalty", 1.0)),
            "highway": hw,
            "name": d.get("name") or "Unnamed",
            "geometry": coords,
        })

    ref_lat, ref_lon = ro.get_map_center()
    payload = {
        "metadata": {
            "source_osm": osm_name,
            "campus_name": ro.campus_display_name,
            "main_nodes": len(nodes),
            "main_edges": len(edges),
            "destinations_count": len(destinations_list),
            "ref_lat": round(ref_lat, 8),
            "ref_lon": round(ref_lon, 8),
            "geofence_start_shrink_m": GEOFENCE_START_SHRINK_M,
            "geofence_stop_expand_m": GEOFENCE_STOP_EXPAND_M,
            "geofence_clip_buffer_m": GEOFENCE_CLIP_BUFFER_M,
        },
        "main_gate": (
            {"lat": round(ro.main_gate[0], 7), "lon": round(ro.main_gate[1], 7)}
            if ro.main_gate
            else None
        ),
        "boundary_polygon": [[round(lat, 7), round(lon, 7)] for lat, lon in ro.campus_boundary_coords],
        "nodes": nodes,
        "edges": edges,
        "destinations": destinations_list,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def check_vosk_oov(destinations_list, model_dir=None):
    """Return list of (spoken_name, osm_oov_words, recommended_in_vocab_aliases)."""
    m_dir = model_dir or str(PROJECT_ROOT / "models" / "vosk" / "vosk-model-small-en-us-0.15")
    if not os.path.isdir(m_dir):
        return []
    try:
        import vosk
        vosk.SetLogLevel(-1)
        m = vosk.Model(m_dir)
    except Exception:
        return []

    report = []
    for entry in destinations_list:
        raw_toks = re.sub(r"[^a-z0-9\s]", " ", entry["osm_name"].lower()).split()
        raw_oov = [w for w in raw_toks if m.vosk_model_find_word(w) < 0]
        spoken_toks = re.sub(r"[^a-z0-9\s]", " ", entry["spoken_name"].lower()).split()
        spoken_oov = [w for w in spoken_toks if m.vosk_model_find_word(w) < 0]
        in_vocab_aliases = []
        for al in entry.get("aliases", []):
            toks = re.sub(r"[^a-z0-9\s]", " ", al.lower()).split()
            if toks and all(m.vosk_model_find_word(w) >= 0 for w in toks):
                in_vocab_aliases.append(al)
        report.append({
            "osm_name": entry["osm_name"],
            "spoken_name": entry["spoken_name"],
            "raw_oov": raw_oov,
            "spoken_oov": spoken_oov,
            "in_vocab_aliases": in_vocab_aliases,
        })
    return report


def build_college_files(
    osm_path=None,
    dest_out=None,
    graph_out=None,
):
    osm_p = str(osm_path or (PROJECT_ROOT / "college.osm"))
    dest_p = str(dest_out or (PROJECT_ROOT / "college_destinations.json"))
    graph_p = str(graph_out or (PROJECT_ROOT / "college_graph.json"))

    ro = RouteOptimizer(osm_file=osm_p)
    combined = {**ro.destinations, **ro.landmarks}

    dest_entries = []
    graph_dests = []
    for name, info in combined.items():
        spoken, aliases = _auto_spoken_and_aliases(name)
        entry = {
            "osm_name": name,
            "spoken_name": spoken,
            "type": info.get("type", "building"),
            "aliases": aliases,
        }
        dest_entries.append(entry)
        graph_dests.append({
            "osm_name": name,
            "spoken_name": spoken,
            "type": info.get("type", "building"),
            "has_entrance": bool(info.get("has_entrance", False)),
            "lat": round(float(info["lat"]), 7),
            "lon": round(float(info["lon"]), 7),
            "aliases": aliases,
        })

    with open(dest_p, "w", encoding="utf-8") as f:
        json.dump({"destinations": dest_entries}, f, indent=2)

    graph_payload = export_graph_json(ro, graph_dests, graph_p, osm_name=os.path.basename(osm_p))
    oov_report = check_vosk_oov(dest_entries)
    return ro, dest_entries, graph_payload, oov_report


if __name__ == "__main__":
    ro, dests, graph_payload, oov = build_college_files()
    stats = ro.graph_stats
    print("\n=== College Map Build Report (college.osm) ===")
    print(f"Campus name     : {ro.campus_display_name}")
    print(f"Main walk graph : {stats['main_nodes']} nodes, {stats['main_edges']} edges (directed pairs)")
    print(f"All walk graph  : {stats['all_walk_nodes']} nodes, {stats['all_walk_edges']} edges")
    print(f"Components      : {stats['all_walk_components']} total -> sizes {stats['component_sizes']}")
    print(f"Main gate point : {ro.main_gate}")
    print(f"Places found    : {len(dests)}")
    for idx, d in enumerate(dests, 1):
        print(f"  {idx:2d}. {d['spoken_name']:28s} (OSM: {d['osm_name']}) aliases={d['aliases']}")
    print("\n=== Vosk OOV Analysis (college_destinations.json) ===")
    for r in oov:
        if r["raw_oov"] or r["spoken_oov"]:
            print(
                f"  OOV in '{r['osm_name']}': raw_oov={r['raw_oov']} | "
                f"spoken='{r['spoken_name']}' (spoken_oov={r['spoken_oov']}) | "
                f"in-vocab aliases={r['in_vocab_aliases']}"
            )
    print("Done generating college_destinations.json and college_graph.json.")
