"""
Field tool to record a walked footpath from live GPS fixes, simplify the track,
and stitch it cleanly onto the nearest existing paths in <campus>_graph.json
(e.g. college_graph.json).

Usage:
  python tools/record_path.py --campus college
  python tools/record_path.py --campus college --name "Library Shortcut" --max-accuracy 15
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config_manager import get_campus_files
from gps_receiver import GPS_FILENAME, get_current_location
from turn_by_turn_core import haversine_m, meters_per_deg


DEFAULT_TOLERANCE_M = 2.5
DEFAULT_MAX_ACCURACY_M = 15.0
DEFAULT_MAX_AGE_SEC = 10.0


def _perp_dist_m(pt, start, end, m_lat, m_lon):
    """Perpendicular distance in meters from pt=(lat, lon) to segment start->end."""
    ax, ay = start[1] * m_lon, start[0] * m_lat
    bx, by = end[1] * m_lon, end[0] * m_lat
    px, py = pt[1] * m_lon, pt[0] * m_lat
    dx, dy = bx - ax, by - ay
    len2 = dx * dx + dy * dy
    if len2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
    cx, cy = ax + t * dx, ay + t * dy
    return math.hypot(px - cx, py - cy)


def simplify_track_rdp(points, tolerance_m=DEFAULT_TOLERANCE_M):
    """Ramer-Douglas-Peucker simplification of [(lat, lon), ...] in metric tolerance_m."""
    pts = [(float(lat), float(lon)) for lat, lon in (points or [])]
    if len(pts) <= 2 or float(tolerance_m) <= 0.0:
        return pts

    ref_lat = sum(p[0] for p in pts) / len(pts)
    m_lat, m_lon = meters_per_deg(ref_lat)
    tol = float(tolerance_m)

    def _rdp(sub):
        if len(sub) <= 2:
            return sub
        start, end = sub[0], sub[-1]
        max_d = -1.0
        max_i = 0
        for i in range(1, len(sub) - 1):
            d = _perp_dist_m(sub[i], start, end, m_lat, m_lon)
            if d > max_d:
                max_d = d
                max_i = i
        if max_d > tol:
            left = _rdp(sub[: max_i + 1])
            right = _rdp(sub[max_i:])
            return left[:-1] + right
        return [start, end]

    return _rdp(pts)


def _polyline_length_m(pts):
    total = 0.0
    for (a_lat, a_lon), (b_lat, b_lon) in zip(pts[:-1], pts[1:]):
        total += haversine_m(a_lat, a_lon, b_lat, b_lon)
    return total


def _snap_to_graph_node_or_edge(lat, lon, nodes_list, edges_list, snap_node_threshold_m=8.0):
    """
    Find nearest existing graph node or point along any existing edge geometry.
    Returns dict {'type': 'node'|'edge', ...}.
    """
    best_node = None
    for nd in nodes_list:
        d = haversine_m(lat, lon, nd["lat"], nd["lon"])
        if best_node is None or d < best_node["dist_m"]:
            best_node = {"type": "node", "node_id": str(nd["id"]), "lat": nd["lat"], "lon": nd["lon"], "dist_m": d}

    if best_node is not None and best_node["dist_m"] <= float(snap_node_threshold_m):
        return best_node

    m_lat, m_lon = meters_per_deg(float(lat))
    best_edge = None
    for idx, edge in enumerate(edges_list):
        geom = edge.get("geometry") or []
        if len(geom) < 2:
            continue
        for seg_i in range(len(geom) - 1):
            a = geom[seg_i]
            b = geom[seg_i + 1]
            ax, ay = a[1] * m_lon, a[0] * m_lat
            bx, by = b[1] * m_lon, b[0] * m_lat
            px, py = lon * m_lon, lat * m_lat
            dx, dy = bx - ax, by - ay
            len2 = dx * dx + dy * dy
            t = 0.0 if len2 <= 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
            s_lat = a[0] + t * (b[0] - a[0])
            s_lon = a[1] + t * (b[1] - a[1])
            d_m = haversine_m(lat, lon, s_lat, s_lon)
            if best_edge is None or d_m < best_edge["dist_m"]:
                best_edge = {
                    "type": "edge",
                    "edge_idx": idx,
                    "seg_idx": seg_i,
                    "t": t,
                    "lat": round(float(s_lat), 7),
                    "lon": round(float(s_lon), 7),
                    "dist_m": d_m,
                }

    if best_edge is not None and (best_node is None or best_edge["dist_m"] < best_node["dist_m"]):
        return best_edge
    return best_node


def stitch_path_into_graph(
    graph_path,
    track_points,
    name="Recorded Footpath",
    highway="footway",
    tolerance_m=DEFAULT_TOLERANCE_M,
):
    """
    Simplify track_points, attach endpoints to the nearest existing paths/nodes in graph_path,
    and save updated JSON atomically. Returns summary dict.
    """
    if not os.path.exists(graph_path):
        raise FileNotFoundError(f"Campus graph JSON not found: '{graph_path}'")
    with open(graph_path, "r", encoding="utf-8") as f:
        graph_data = json.load(f)

    nodes = list(graph_data.get("nodes", []))
    edges = list(graph_data.get("edges", []))
    simp_pts = simplify_track_rdp(track_points, tolerance_m=tolerance_m)
    if len(simp_pts) < 2 or _polyline_length_m(simp_pts) < 1.0:
        raise ValueError("Recorded path is too short (< 1.0 m) or has fewer than 2 points.")

    used_ids = {str(nd["id"]) for nd in nodes}

    def _next_id(prefix):
        i = 1
        while f"{prefix}_{i}" in used_ids:
            i += 1
        nid = f"{prefix}_{i}"
        used_ids.add(nid)
        return nid

    def _connect_endpoint(pt_lat, pt_lon):
        snap = _snap_to_graph_node_or_edge(pt_lat, pt_lon, nodes, edges)
        if snap is None:
            nid = _next_id("rec_node")
            nodes.append({"id": nid, "lat": round(pt_lat, 7), "lon": round(pt_lon, 7)})
            return nid, (pt_lat, pt_lon), 0.0

        if snap["type"] == "node":
            return snap["node_id"], (snap["lat"], snap["lon"]), snap["dist_m"]

        # Split existing edge geometry cleanly at snap point
        e_idx = snap["edge_idx"]
        orig = edges.pop(e_idx)
        geom = list(orig["geometry"])
        s_i = snap["seg_idx"]
        j_lat, j_lon = snap["lat"], snap["lon"]
        junc_id = _next_id("rec_junc")
        nodes.append({"id": junc_id, "lat": j_lat, "lon": j_lon})

        first_geom = geom[: s_i + 1] + [[j_lat, j_lon]]
        second_geom = [[j_lat, j_lon]] + geom[s_i + 1 :]
        pen = float(orig.get("road_penalty", 1.0))

        for (su, sv, sg) in ((orig["u"], junc_id, first_geom), (junc_id, orig["v"], second_geom)):
            seg_len = max(0.5, _polyline_length_m([(p[0], p[1]) for p in sg]))
            edges.append({
                "u": str(su),
                "v": str(sv),
                "key": 0,
                "length_m": round(seg_len, 4),
                "safe_weight": round(seg_len * pen, 4),
                "road_penalty": pen,
                "highway": orig.get("highway", "footway"),
                "name": orig.get("name", "Unnamed"),
                "geometry": [[round(float(p[0]), 7), round(float(p[1]), 7)] for p in sg],
                "custom": bool(orig.get("custom", True)),
            })

        # Also split any paired reverse edge (v -> u) if present on same segment
        rev_idx = None
        for r_i, re_edge in enumerate(edges):
            if str(re_edge.get("u")) == str(orig["v"]) and str(re_edge.get("v")) == str(orig["u"]):
                rev_idx = r_i
                break
        if rev_idx is not None:
            edges.pop(rev_idx)
            for (su, sv, sg) in ((orig["v"], junc_id, list(reversed(second_geom))), (junc_id, orig["u"], list(reversed(first_geom)))):
                seg_len = max(0.5, _polyline_length_m([(p[0], p[1]) for p in sg]))
                edges.append({
                    "u": str(su),
                    "v": str(sv),
                    "key": 0,
                    "length_m": round(seg_len, 4),
                    "safe_weight": round(seg_len * pen, 4),
                    "road_penalty": pen,
                    "highway": orig.get("highway", "footway"),
                    "name": orig.get("name", "Unnamed"),
                    "geometry": [[round(float(p[0]), 7), round(float(p[1]), 7)] for p in sg],
                    "custom": bool(orig.get("custom", True)),
                })

        return junc_id, (j_lat, j_lon), snap["dist_m"]

    u_id, (u_lat, u_lon), start_snap_m = _connect_endpoint(simp_pts[0][0], simp_pts[0][1])
    v_id, (v_lat, v_lon), end_snap_m = _connect_endpoint(simp_pts[-1][0], simp_pts[-1][1])
    if u_id == v_id:
        v_id = _next_id("rec_end")
        nodes.append({"id": v_id, "lat": round(simp_pts[-1][0], 7), "lon": round(simp_pts[-1][1], 7)})

    full_pts = [(u_lat, u_lon)]
    if len(simp_pts) > 2:
        full_pts.extend(simp_pts[1:-1])
    full_pts.append((v_lat, v_lon))

    path_len_m = max(1.0, _polyline_length_m(full_pts))
    geom_fwd = [[round(float(a), 7), round(float(b), 7)] for a, b in full_pts]
    geom_rev = list(reversed(geom_fwd))

    edges.append({
        "u": str(u_id),
        "v": str(v_id),
        "key": 0,
        "length_m": round(path_len_m, 4),
        "safe_weight": round(path_len_m, 4),
        "road_penalty": 1.0,
        "highway": str(highway),
        "name": str(name),
        "geometry": geom_fwd,
        "custom": True,
        "source": "recorded",
    })
    edges.append({
        "u": str(v_id),
        "v": str(u_id),
        "key": 0,
        "length_m": round(path_len_m, 4),
        "safe_weight": round(path_len_m, 4),
        "road_penalty": 1.0,
        "highway": str(highway),
        "name": str(name),
        "geometry": geom_rev,
        "custom": True,
        "source": "recorded",
    })

    graph_data["nodes"] = nodes
    graph_data["edges"] = edges
    meta = graph_data.setdefault("metadata", {})
    meta["main_nodes"] = len(nodes)
    meta["main_edges"] = len(edges)

    tmp = f"{graph_path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(graph_data, f, indent=2)
    os.replace(tmp, graph_path)

    return {
        "u": u_id,
        "v": v_id,
        "raw_points": len(track_points),
        "simplified_points": len(full_pts),
        "length_m": round(path_len_m, 2),
        "start_snap_m": round(start_snap_m, 2),
        "end_snap_m": round(end_snap_m, 2),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Record a walked GPS footpath and add it to campus graph JSON.")
    parser.add_argument("--campus", type=str, default=None, help="Campus key ('siddaganga_mutt' or 'college')")
    parser.add_argument("--name", type=str, default="Recorded Footpath", help="Footpath name")
    parser.add_argument("--highway", type=str, default="footway", help="OSM highway tag (default: footway)")
    parser.add_argument("--tolerance-m", type=float, default=DEFAULT_TOLERANCE_M, help="RDP simplification tolerance in meters (default: 2.5)")
    parser.add_argument("--max-accuracy", type=float, default=DEFAULT_MAX_ACCURACY_M, help="Max GPS accuracy in meters (default: 15)")
    parser.add_argument("--gps-file", type=str, default=GPS_FILENAME, help="Path to latest_gps.json")
    parser.add_argument("--graph-file", type=str, default=None, help="Explicit graph JSON path override")
    args = parser.parse_args(argv)

    files = get_campus_files(campus=args.campus)
    graph_path = args.graph_file or files["graph_file"]
    from tools.export_campus_graph import ensure_campus_graph

    ensure_campus_graph(graph_path, files["osm_file"], files["destinations_file"])

    stop_event = threading.Event()

    def _wait_stop():
        try:
            sys.stdin.readline()
        except Exception:
            pass
        stop_event.set()

    print(f"[RecordPath] Campus: {files['display_name']} -> {graph_path}")
    print(f"[RecordPath] Recording live GPS fixes (accuracy < {args.max_accuracy:.0f} m). Walk the path, then press ENTER to stop & save.")
    threading.Thread(target=_wait_stop, daemon=True).start()

    pts = []
    seen = set()
    try:
        while not stop_event.is_set():
            loc = get_current_location(filename=args.gps_file)
            if loc is not None and loc.lat is not None and loc.lon is not None:
                acc = float(loc.accuracy) if loc.accuracy is not None else 999.0
                if loc.age <= DEFAULT_MAX_AGE_SEC and acc < float(args.max_accuracy):
                    key = (loc.phone_time, loc.received_at)
                    if key not in seen:
                        seen.add(key)
                        lat, lon = float(loc.lat), float(loc.lon)
                        if not pts or haversine_m(pts[-1][0], pts[-1][1], lat, lon) >= 1.0:
                            pts.append((lat, lon))
                            print(f"[RecordPath] Point #{len(pts)}: ({lat:.7f}, {lon:.7f}) acc={acc:.1f}m")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[RecordPath] Stopping recording...")

    if len(pts) < 2:
        print(f"[RecordPath] Aborted: need at least 2 valid GPS points >= 1 m apart (got {len(pts)}).")
        return 1

    res = stitch_path_into_graph(
        graph_path=graph_path,
        track_points=pts,
        name=args.name,
        highway=args.highway,
        tolerance_m=args.tolerance_m,
    )
    print(
        f"[RecordPath] Saved '{args.name}' ({res['length_m']} m, {res['raw_points']} -> {res['simplified_points']} pts, "
        f"connected {res['u']} <-> {res['v']}) to {graph_path}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
