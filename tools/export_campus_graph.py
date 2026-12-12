"""
Export a campus walking graph (OSM roads + any GPS-recorded footpaths) to JSON.

The JSON (campus_graph.json for the Mutt, college_graph.json for the college) is used by
tools/simulate_walk.py, tools/virtual_walk.py, tools/record_path.py and preflight, and the
router merges the footpaths recorded with tools/record_path.py ("custom" edges) from it.

Usage:
    python tools/export_campus_graph.py                     # active campus from config.json
    python tools/export_campus_graph.py --campus college

Re-exporting keeps every custom (recorded) footpath that is already in the file.
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _read_custom_edges(graph_path):
    """Return (custom_edges, nodes_used_by_them) from an existing graph JSON, or ([], [])."""
    if not graph_path or not os.path.exists(graph_path):
        return [], []
    try:
        with open(graph_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return [], []
    custom = [e for e in data.get("edges", []) if e.get("custom")]
    used = {str(e.get("u")) for e in custom} | {str(e.get("v")) for e in custom}
    nodes = [n for n in data.get("nodes", []) if str(n.get("id")) in used]
    return custom, nodes


def export_campus_graph(osm_path, destinations_path, out_path, route_optimizer=None):
    """Build the walking graph from `osm_path` and write it to `out_path`.

    Custom (GPS-recorded) footpaths already present in `out_path` are preserved.
    Returns the written payload dict.
    """
    from route_optimizer import RouteOptimizer
    from tools.build_college_map import export_graph_json
    from turn_by_turn_core import load_destinations

    custom_edges, custom_nodes = _read_custom_edges(out_path)

    ro = route_optimizer or RouteOptimizer(osm_file=str(osm_path))
    dests = load_destinations(str(destinations_path), route_optimizer=ro)
    graph_dests = []
    for d in dests:
        if d.get("lat") is None or d.get("lon") is None:
            continue
        graph_dests.append({
            "osm_name": d.get("osm_name"),
            "spoken_name": d.get("spoken_name"),
            "type": d.get("type", "building"),
            "has_entrance": bool(d.get("has_entrance", False)),
            "is_water": bool(d.get("is_water", False)),
            "lat": round(float(d["lat"]), 7),
            "lon": round(float(d["lon"]), 7),
            "aliases": list(d.get("aliases", [])),
        })

    payload = export_graph_json(ro, graph_dests, str(out_path), osm_name=os.path.basename(str(osm_path)))

    if custom_edges:
        known = {str(n["id"]) for n in payload["nodes"]}
        payload["nodes"].extend(n for n in custom_nodes if str(n.get("id")) not in known)
        payload["edges"].extend(custom_edges)
        payload["metadata"]["custom_edges"] = len(custom_edges)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
    return payload


def ensure_campus_graph(graph_path, osm_path, destinations_path, route_optimizer=None, log=print):
    """Create the graph JSON if it does not exist yet (fresh clone). Returns graph_path."""
    graph_path = str(graph_path)
    if os.path.exists(graph_path):
        return graph_path
    log(f"[Campus Graph] '{os.path.basename(graph_path)}' not found - generating it from "
        f"{os.path.basename(str(osm_path))} ...")
    export_campus_graph(osm_path, destinations_path, graph_path, route_optimizer=route_optimizer)
    return graph_path


def main(argv=None):
    from config_manager import get_campus_files

    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--campus", default=None, help="siddaganga_mutt (default from config.json) or college")
    args = parser.parse_args(argv)

    files = get_campus_files(args.campus)
    payload = export_campus_graph(files["osm_file"], files["destinations_file"], files["graph_file"])
    meta = payload["metadata"]
    print(f"[Campus Graph] Wrote {files['graph_file']}")
    print(f"  campus: {meta.get('campus_name')} | nodes: {len(payload['nodes'])} | edges: {len(payload['edges'])} "
          f"| recorded footpaths kept: {meta.get('custom_edges', 0)} | destinations: {meta.get('destinations_count')}")


if __name__ == "__main__":
    main()
