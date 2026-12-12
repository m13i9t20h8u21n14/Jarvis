import csv
import difflib
import json
import math
import os
import xml.etree.ElementTree as ET
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points
from pyproj import Transformer

try:
    from config_manager import get_nav_tuning as _get_nav_tuning
except ImportError:
    _get_nav_tuning = None

from hazard_database import HazardDatabase

try:
    from gps_receiver import parse_phone_timestamp as _parse_phone_timestamp
except ImportError:
    _parse_phone_timestamp = None

try:
    import osmnx as ox
    import networkx as nx
    OSMNX_AVAILABLE = True
except ImportError:
    OSMNX_AVAILABLE = False
    print("Warning: osmnx is not installed. Campus routing disabled.")


ALLOWED_WALK_HIGHWAYS = {
    "residential",
    "service",
    "unclassified",
    "tertiary",
    "footway",
    "path",
    "steps",
    "pedestrian",
}

# Start points farther than this from the nearest mapped path get an explicit
# "walk to the path" leg (otherwise the gap counts as off-route and step counts are short).
APPROACH_MIN_M = 3.0

MIN_STEP_LENGTH_M = 0.5
MAX_STEP_LENGTH_M = 1.0
DEFAULT_STEP_LENGTH_M = 0.75
MAX_FIX_AGE_SEC = 10.0
MAX_FIX_ACCURACY_M = 25.0
START_MAX_FIX_ACCURACY_M = 30.0
MAX_FUTURE_SKEW_SEC = 5.0
RECENT_GOOD_FIX_WINDOW_SEC = 5.0
WORSE_ACCURACY_MULTIPLIER = 2.0
WORSE_ACCURACY_MIN_DELTA_M = 10.0
GPS_REJECT_LOG_INTERVAL_SEC = 5.0
GEOFENCE_START_SHRINK_M = 10.0
GEOFENCE_STOP_EXPAND_M = 15.0
GEOFENCE_CLIP_BUFFER_M = 5.0
GEOFENCE_STOP_CONSECUTIVE_FIXES = 3
LAST_LEG_WARN_M = 60.0


def compute_calibrated_step_length(start_lat, start_lon, end_lat, end_lon, num_steps=20):
    """Compute step_length = GPS distance / num_steps; return float or None if outside [0.5, 1.0] m."""
    dist_m = RouteOptimizer.haversine(start_lat, start_lon, end_lat, end_lon)
    step_len = dist_m / float(num_steps)
    if MIN_STEP_LENGTH_M <= step_len <= MAX_STEP_LENGTH_M:
        return round(step_len, 4)
    return None


class RouteOptimizer:
    def __init__(
        self,
        hazard_db: HazardDatabase = None,
        osm_file: str = "siddaganga.osm",
        risk_csv: str = None,
        max_fix_accuracy_m: float = None,
        start_max_accuracy_m: float = None,
        graph_json_file: str = None,
        campus_name: str = None,
    ):
        self.hazard_db = hazard_db
        self.osm_file = osm_file
        self.risk_csv = risk_csv
        self.graph_json_file = graph_json_file
        self.campus_display_name = campus_name or "Siddaganga Mutt"

        tuning = _get_nav_tuning() if _get_nav_tuning is not None else {}
        self.max_fix_accuracy_m = float(
            max_fix_accuracy_m
            if max_fix_accuracy_m is not None
            else tuning.get("gps_max_accuracy_m", MAX_FIX_ACCURACY_M)
        )
        self.start_max_accuracy_m = float(
            start_max_accuracy_m
            if start_max_accuracy_m is not None
            else tuning.get("gps_start_max_accuracy_m", max(START_MAX_FIX_ACCURACY_M, self.max_fix_accuracy_m))
        )

        self.graph = None
        self.graph_stats = {}
        self.road_risk_scores = self._load_road_risk_scores(risk_csv)

        self.campus_polygon = None
        self.campus_poly_proj = None
        self.clip_poly_proj = None
        self.start_poly_proj = None
        self.stop_poly_proj = None
        self._to_metric_crs = None
        self.campus_boundary_coords = []

        self.destinations = {}
        self.landmarks = {}
        self.missing_entrance_buildings = []
        self.boundary_exit_edges = []
        self.main_gate = None

        # Geofence hysteresis tracking state for active navigation
        self.nav_active = False
        self.outside_streak = 0
        self._last_checked_fix_key = None
        self._newest_phone_ts = None
        self._recent_valid_fixes = []
        self.last_reject_reason = None
        self._last_reject_log = (None, 0.0)

        if osm_file and os.path.exists(osm_file):
            self.load_campus_map(osm_file, graph_json_file=graph_json_file)
        else:
            print(f"[Route Optimizer] Warning: '{osm_file}' not found.")

    def _load_road_risk_scores(self, csv_file):
        """Load per-segment road risk scores (0-100) keyed by OSM way ID string."""
        scores = {}
        if not csv_file or not os.path.exists(csv_file):
            return scores
        try:
            with open(csv_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    seg_id = str(row.get("Area/Road Segment ID", "")).strip()
                    if not seg_id:
                        continue
                    raw_score = row.get("Risk Score (0–100)") or row.get("Risk Score (0-100)") or 0
                    try:
                        scores[seg_id] = float(raw_score)
                    except (TypeError, ValueError):
                        continue
        except Exception as e:
            print(f"[Route Optimizer] Warning: Failed reading risk scores CSV: {e}")
        return scores

    def _risk_score_to_penalty(self, score):
        """Convert GIS risk score (0-100) to routing weight multiplier."""
        if score >= 75:
            return 3.0
        if score >= 65:
            return 2.5
        if score >= 55:
            return 2.0
        if score >= 45:
            return 1.5
        return 1.0

    def get_road_penalty(self, osmid=None, highway=None):
        """
        Return routing penalty multiplier from road risk scores and highway class:
        primary >= 3.0x, unclassified 1.5x, service/residential/footway/path/steps 1.0x.
        """
        hw_penalties = {
            "motorway": 3.5,
            "trunk": 3.5,
            "primary": 3.0,
            "primary_link": 3.0,
            "secondary": 2.5,
            "secondary_link": 2.5,
            "tertiary": 2.0,
            "tertiary_link": 2.0,
            "unclassified": 1.5,
            "service": 1.0,
            "residential": 1.0,
            "footway": 1.0,
            "path": 1.0,
            "steps": 1.0,
            "living_street": 1.0,
            "pedestrian": 1.0,
        }

        csv_pen = 1.0
        if osmid is not None:
            osmids = osmid if isinstance(osmid, list) else [osmid]
            for oid in osmids:
                if str(oid) in self.road_risk_scores:
                    csv_pen = max(csv_pen, self._risk_score_to_penalty(self.road_risk_scores[str(oid)]))

        hw_pen = 1.0
        if highway is not None:
            hws = highway if isinstance(highway, list) else [highway]
            for h in hws:
                hw_pen = max(hw_pen, hw_penalties.get(str(h).lower(), 1.0))

        return max(csv_pen, hw_pen)

    def _merge_custom_graph_edges(self, graph_json_file):
        """Merge custom GPS-recorded footpath edges (custom=True) from graph JSON into self.graph."""
        if not graph_json_file or not os.path.exists(graph_json_file) or self.graph is None:
            return 0
        try:
            with open(graph_json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            print(f"[Route Optimizer] Warning: failed reading graph JSON '{graph_json_file}': {exc}")
            return 0

        node_coords = {}
        for nd in data.get("nodes", []):
            nid = nd.get("id")
            if nid is not None and nd.get("lat") is not None and nd.get("lon") is not None:
                node_coords[str(nid)] = (float(nd["lat"]), float(nd["lon"]))

        added = 0
        for edge in data.get("edges", []):
            if not edge.get("custom"):
                continue
            geom = edge.get("geometry") or []
            if len(geom) < 2:
                continue
            u_raw, v_raw = edge.get("u"), edge.get("v")
            u_id = int(u_raw) if str(u_raw).lstrip("-").isdigit() else str(u_raw)
            v_id = int(v_raw) if str(v_raw).lstrip("-").isdigit() else str(v_raw)
            if u_id not in self.graph.nodes:
                u_lat, u_lon = node_coords.get(str(u_raw), (float(geom[0][0]), float(geom[0][1])))
                self.graph.add_node(u_id, y=float(u_lat), x=float(u_lon))
            if v_id not in self.graph.nodes:
                v_lat, v_lon = node_coords.get(str(v_raw), (float(geom[-1][0]), float(geom[-1][1])))
                self.graph.add_node(v_id, y=float(v_lat), x=float(v_lon))

            pts_lonlat = [(float(pt[1]), float(pt[0])) for pt in geom]
            length_m = float(edge.get("length_m") or self._polyline_haversine_m(pts_lonlat) or 1.0)
            pen = float(edge.get("road_penalty", 1.0))
            hw = edge.get("highway", "footway")
            nm = edge.get("name", "Campus Footpath")
            self.graph.add_edge(
                u_id,
                v_id,
                length=length_m,
                safe_weight=length_m * pen,
                road_penalty=pen,
                highway=hw,
                name=nm,
                geometry=LineString(pts_lonlat),
            )
            self.graph.add_edge(
                v_id,
                u_id,
                length=length_m,
                safe_weight=length_m * pen,
                road_penalty=pen,
                highway=hw,
                name=nm,
                geometry=LineString(list(reversed(pts_lonlat))),
            )
            added += 1
        return added

    def load_campus_map(self, osm_file="siddaganga.osm", graph_json_file=None):
        """Load campus boundary polygon (or bbox fallback), destinations, and penalized walk graph."""
        if not OSMNX_AVAILABLE:
            return False
        if not os.path.exists(osm_file):
            print(f"[Route Optimizer] Error: '{osm_file}' does not exist.")
            return False

        tree = ET.parse(osm_file)
        root = tree.getroot()

        xml_nodes = {}
        gate_candidates = []
        for n in root.findall("node"):
            nid = n.get("id")
            tags = {t.get("k"): t.get("v") for t in n.findall("tag")}
            lat = float(n.get("lat"))
            lon = float(n.get("lon"))
            xml_nodes[nid] = (lat, lon, tags)
            if tags.get("name", "").strip().lower() == "main gate" and self.main_gate is None:
                self.main_gate = (lat, lon)
            elif tags.get("barrier") in ("gate", "lift_gate"):
                gate_candidates.append((nid, lat, lon, tags.get("barrier")))

        xml_ways = []
        mutt_boundary = None
        mutt_boundary_name = None
        edu_boundary = None
        edu_boundary_name = None
        for w in root.findall("way"):
            wid = w.get("id")
            nds = [nd.get("ref") for nd in w.findall("nd")]
            tags = {t.get("k"): t.get("v") for t in w.findall("tag")}
            xml_ways.append((wid, nds, tags))
            is_closed = len(nds) >= 4 and nds[0] == nds[-1]
            if not is_closed:
                continue
            coords = [(xml_nodes[r][1], xml_nodes[r][0]) for r in nds if r in xml_nodes]
            if len(coords) < 4:
                continue
            if tags.get("name") == "Siddaganga Mutt" and mutt_boundary is None:
                mutt_boundary = coords
                mutt_boundary_name = "Siddaganga Mutt"
            elif (
                tags.get("amenity") in ("university", "college", "school", "campus")
                or tags.get("education") in ("university", "college")
                or tags.get("landuse") in ("education", "campus")
            ):
                if edu_boundary is None or len(coords) > len(edu_boundary):
                    edu_boundary = coords
                    edu_boundary_name = (tags.get("name") or "").strip() or None

        boundary_coords = mutt_boundary or edu_boundary
        boundary_name = mutt_boundary_name or edu_boundary_name
        if boundary_coords is None:
            # Fallback to OSM <bounds> or node bounding box
            bounds_el = root.find("bounds")
            if bounds_el is not None:
                min_lat = float(bounds_el.get("minlat"))
                min_lon = float(bounds_el.get("minlon"))
                max_lat = float(bounds_el.get("maxlat"))
                max_lon = float(bounds_el.get("maxlon"))
            elif xml_nodes:
                all_lats = [v[0] for v in xml_nodes.values()]
                all_lons = [v[1] for v in xml_nodes.values()]
                min_lat, max_lat = min(all_lats), max(all_lats)
                min_lon, max_lon = min(all_lons), max(all_lons)
            else:
                raise ValueError(f"Campus boundary and node coordinates missing in '{osm_file}'.")
            boundary_coords = [
                (min_lon, min_lat),
                (max_lon, min_lat),
                (max_lon, max_lat),
                (min_lon, max_lat),
                (min_lon, min_lat),
            ]
            boundary_name = os.path.splitext(os.path.basename(osm_file))[0].replace("_", " ").title()

        if boundary_name and (not self.campus_display_name or self.campus_display_name == "Siddaganga Mutt"):
            self.campus_display_name = boundary_name
        self.campus_boundary_coords = [(lat, lon) for lon, lat in boundary_coords]
        self.campus_polygon = Polygon(boundary_coords)

        # Load unsimplified XML graph and project campus boundary into metric UTM CRS
        g_unsimp = ox.graph_from_xml(osm_file, simplify=False, retain_all=True)
        g_proj = ox.project_graph(g_unsimp)
        proj_crs = g_proj.graph["crs"]
        self._to_metric_crs = Transformer.from_crs("EPSG:4326", proj_crs, always_xy=True)

        proj_coords = [self._to_metric_crs.transform(lon, lat) for lon, lat in boundary_coords]
        self.campus_poly_proj = Polygon(proj_coords)
        self.clip_poly_proj = self.campus_poly_proj.buffer(GEOFENCE_CLIP_BUFFER_M)
        self.start_poly_proj = self.campus_poly_proj.buffer(-GEOFENCE_START_SHRINK_M)
        self.stop_poly_proj = self.campus_poly_proj.buffer(GEOFENCE_STOP_EXPAND_M)

        node_in_clip = {}
        for nid, ndata in g_unsimp.nodes(data=True):
            mx, my = self._to_metric_crs.transform(ndata["x"], ndata["y"])
            node_in_clip[nid] = bool(self.clip_poly_proj.contains(Point(mx, my)))

        # Keep only allowed highway edges whose endpoints both lie inside campus polygon +5 m
        walk_edges = [
            (u, v, k)
            for u, v, k, d in g_unsimp.edges(keys=True, data=True)
            if d.get("highway") in ALLOWED_WALK_HIGHWAYS and node_in_clip.get(u) and node_in_clip.get(v)
        ]
        g_walk_all = g_unsimp.edge_subgraph(walk_edges).copy()
        g_walk_all.remove_nodes_from(list(nx.isolates(g_walk_all)))
        g_walk_all = ox.simplify_graph(g_walk_all)
        g_walk_all.remove_nodes_from(list(nx.isolates(g_walk_all)))

        comp_sizes = sorted(
            [len(c) for c in nx.weakly_connected_components(g_walk_all)],
            reverse=True,
        )
        self.graph = ox.truncate.largest_component(g_walk_all, strongly=False).copy()

        # Assign road penalties & weighted lengths to every edge
        for _u, _v, _k, d in self.graph.edges(keys=True, data=True):
            pen = self.get_road_penalty(d.get("osmid"), d.get("highway"))
            length_m = float(d.get("length", 1.0))
            d["road_penalty"] = pen
            d["safe_weight"] = length_m * pen

        # Identify every road edge connecting the clipped campus component to outside +5 m
        self.boundary_exit_edges = []
        seen_exits = set()
        for u, v, _k, d in g_unsimp.edges(keys=True, data=True):
            hw = d.get("highway")
            if not hw:
                continue
            u_in = u in self.graph.nodes
            v_in = v in self.graph.nodes
            if u_in != v_in:
                in_n, out_n = (u, v) if u_in else (v, u)
                if not node_in_clip.get(out_n, False):
                    oid = d.get("osmid")
                    pair_key = (hw, min(in_n, out_n), max(in_n, out_n), oid)
                    if pair_key in seen_exits:
                        continue
                    seen_exits.add(pair_key)
                    self.boundary_exit_edges.append({
                        "osmid": oid,
                        "highway": hw,
                        "inside_node": in_n,
                        "inside_coords": (g_unsimp.nodes[in_n]["y"], g_unsimp.nodes[in_n]["x"]),
                        "inside_tags": xml_nodes.get(str(in_n), (0, 0, {}))[2],
                        "outside_node": out_n,
                        "outside_coords": (g_unsimp.nodes[out_n]["y"], g_unsimp.nodes[out_n]["x"]),
                        "outside_tags": xml_nodes.get(str(out_n), (0, 0, {}))[2],
                    })

        self.graph_stats = {
            "all_walk_nodes": len(g_walk_all.nodes),
            "all_walk_edges": len(g_walk_all.edges),
            "all_walk_components": len(comp_sizes),
            "component_sizes": comp_sizes,
            "main_nodes": len(self.graph.nodes),
            "main_edges": len(self.graph.edges),
            "main_components": nx.number_weakly_connected_components(self.graph),
        }

        # Collect named buildings (destinations) and named campus landmarks (e.g. Kalyani)
        self.destinations = {}
        self.landmarks = {}
        self.missing_entrance_buildings = []
        for wid, nds, tags in xml_ways:
            if "name" not in tags:
                continue
            b_name = tags["name"].strip()
            pts = [(xml_nodes[r][1], xml_nodes[r][0]) for r in nds if r in xml_nodes]
            if not pts:
                continue
            poly = Polygon(pts) if len(pts) >= 3 else None
            cen = poly.centroid if poly else Point(pts[0])
            if not self.campus_polygon.contains(cen):
                continue

            if "building" in tags:
                entrances = [
                    (r, xml_nodes[r][0], xml_nodes[r][1])
                    for r in nds
                    if r in xml_nodes and "entrance" in xml_nodes[r][2]
                ]
                if entrances:
                    tgt_lat, tgt_lon = entrances[0][1], entrances[0][2]
                    has_entrance = True
                else:
                    tgt_lat, tgt_lon = float(cen.y), float(cen.x)
                    has_entrance = False
                    self.missing_entrance_buildings.append(b_name)

                self.destinations[b_name] = {
                    "name": b_name,
                    "way_id": wid,
                    "lat": tgt_lat,
                    "lon": tgt_lon,
                    "has_entrance": has_entrance,
                    "type": "building",
                    "is_water": tags.get("natural") == "water",
                }
            elif (
                "highway" not in tags
                and tags.get("landuse") not in ("religious", "education", "campus")
                and tags.get("amenity") not in ("university", "college", "school", "campus")
            ):
                self.landmarks[b_name] = {
                    "name": b_name,
                    "way_id": wid,
                    "lat": float(cen.y),
                    "lon": float(cen.x),
                    "has_entrance": False,
                    "type": "landmark",
                    "is_water": tags.get("natural") == "water",
                }

        if self.main_gate is None and gate_candidates and self.graph is not None and len(self.graph.nodes) > 0:
            # Prefer a barrier gate inside the shrunk start geofence (closest to campus buildings if several)
            inside_gates = [g for g in gate_candidates if self.is_inside_start_geofence(g[1], g[2])]
            if inside_gates and self.destinations:
                mean_lat = sum(d["lat"] for d in self.destinations.values()) / len(self.destinations)
                mean_lon = sum(d["lon"] for d in self.destinations.values()) / len(self.destinations)
                pick = min(inside_gates, key=lambda g: self.haversine(g[1], g[2], mean_lat, mean_lon))
            elif inside_gates:
                pick = inside_gates[0]
            else:
                pick = gate_candidates[0]
                inside_nodes = [
                    (float(d["y"]), float(d["x"]), self.haversine(pick[1], pick[2], float(d["y"]), float(d["x"])))
                    for _nid, d in self.graph.nodes(data=True)
                    if self.is_inside_start_geofence(float(d["y"]), float(d["x"]))
                ]
                if inside_nodes:
                    inside_nodes.sort(key=lambda item: item[2])
                    pick = (pick[0], inside_nodes[0][0], inside_nodes[0][1], pick[3])
            self.main_gate = (pick[1], pick[2])

        if self.main_gate is not None and "Main Gate" not in self.landmarks:
            self.landmarks["Main Gate"] = {
                "name": "Main Gate",
                "way_id": "main_gate",
                "lat": float(self.main_gate[0]),
                "lon": float(self.main_gate[1]),
                "has_entrance": True,
                "type": "landmark",
                "is_water": False,
            }

        custom_added = self._merge_custom_graph_edges(graph_json_file or self.graph_json_file)
        if custom_added:
            self.graph_stats["custom_edges"] = custom_added
            self.graph_stats["main_nodes"] = len(self.graph.nodes)
            self.graph_stats["main_edges"] = len(self.graph.edges)

        print(
            f"[Route Optimizer] Loaded '{osm_file}': "
            f"walk graph {len(self.graph.nodes)} nodes, {len(self.graph.edges)} edges "
            f"(main of {len(comp_sizes)} components: {comp_sizes}); "
            f"{len(self.destinations)} campus destinations."
        )
        if self.missing_entrance_buildings:
            print(
                "[Route Optimizer WARNING] Buildings lacking entrance=* node (using centroid): "
                + ", ".join(self.missing_entrance_buildings)
            )
        return True

    def is_inside_start_geofence(self, lat, lon):
        """True if point is inside the campus boundary shrunk by 10 m."""
        if self.start_poly_proj is None or self._to_metric_crs is None:
            return False
        mx, my = self._to_metric_crs.transform(float(lon), float(lat))
        return bool(self.start_poly_proj.contains(Point(mx, my)))

    def is_inside_stop_geofence(self, lat, lon):
        """True if point is inside the campus boundary expanded by 15 m."""
        if self.stop_poly_proj is None or self._to_metric_crs is None:
            return False
        mx, my = self._to_metric_crs.transform(float(lon), float(lat))
        return bool(self.stop_poly_proj.contains(Point(mx, my)))

    def is_outside_stop_geofence(self, lat, lon):
        """True if point is outside the campus boundary expanded by 15 m."""
        return not self.is_inside_stop_geofence(lat, lon)

    def distance_outside_campus_m(self, lat, lon):
        """Return metric distance outside campus_poly_proj in meters (0.0 if inside)."""
        if self.campus_poly_proj is None or self._to_metric_crs is None:
            return None
        mx, my = self._to_metric_crs.transform(float(lon), float(lat))
        pt = Point(mx, my)
        if self.campus_poly_proj.contains(pt):
            return 0.0
        return float(self.campus_poly_proj.distance(pt))

    def format_outside_geofence_message(self, lat, lon):
        """Return 'You are about X metres outside <campus>.' using projected distance."""
        cname = getattr(self, "campus_display_name", None) or "Siddaganga Mutt"
        dist_m = self.distance_outside_campus_m(lat, lon)
        if dist_m is None:
            return f"Navigation is only available inside {cname}."
        dist_rounded = max(1, int(round(dist_m)))
        return f"You are about {dist_rounded} metres outside {cname}."

    def _prune_recent_valid_fixes(self, now_epoch, max_acc=None):
        """Keep only valid fixes observed within the last RECENT_GOOD_FIX_WINDOW_SEC."""
        limit = float(max_acc if max_acc is not None else self.start_max_accuracy_m)
        kept = []
        for obs_t, ref_ts, acc_f, fix_obj in self._recent_valid_fixes:
            if (now_epoch - obs_t) > RECENT_GOOD_FIX_WINDOW_SEC:
                continue
            if acc_f > limit:
                continue
            if ref_ts is not None and (now_epoch - ref_ts) > MAX_FIX_AGE_SEC:
                continue
            kept.append((obs_t, ref_ts, acc_f, fix_obj))
        self._recent_valid_fixes = kept
        return kept

    def _reject_fix(self, reason, fix=None, age=None):
        """Record why a fix was rejected and print it (same reason at most every 5 s)."""
        import time as _time

        self.last_reject_reason = reason
        now = _time.time()
        last_reason, last_t = getattr(self, "_last_reject_log", (None, 0.0))
        if reason != last_reason or (now - last_t) >= GPS_REJECT_LOG_INTERVAL_SEC:
            details = ""
            if isinstance(fix, dict):
                details = (f" | lat={fix.get('lat')} lon={fix.get('lon')} acc={fix.get('accuracy')} "
                           f"speed={fix.get('speed')}")
            if age is not None:
                try:
                    details += f" age={float(age):.1f}s"
                except (TypeError, ValueError):
                    pass
            print(f"[GPS Reject] {reason}{details}")
            self._last_reject_log = (reason, now)
        return False, "Waiting for location."

    def validate_gps_fix(self, loc, for_start=False):
        """
        Validate a GPS fix returned by get_current_location() or synthetic fix dict/tuple.
        Uses start_max_accuracy_m (default 30 m) when for_start=True, else max_fix_accuracy_m (25 m).
        Enforces fix timestamp age, rejects > 2x accuracy regressions vs valid fixes in the
        last 5 s, and ignores out-of-order fixes older than the newest accepted fix during active nav.
        Returns (valid: bool, error_message: str | None).
        """
        import time as _time

        now_epoch = _time.time()
        acc_limit = self.start_max_accuracy_m if for_start else self.max_fix_accuracy_m
        recent_good = self._prune_recent_valid_fixes(now_epoch, max_acc=acc_limit)

        if loc is None:
            return self._reject_fix("no usable GPS fix from the last 10 s")

        if isinstance(loc, dict):
            fix = loc
            age = loc.get("age")
        elif hasattr(loc, "fix") and hasattr(loc, "age"):
            fix = loc.fix
            age = loc.age
        elif isinstance(loc, (tuple, list)) and len(loc) == 2 and isinstance(loc[0], dict):
            fix, age = loc[0], loc[1]
        else:
            return self._reject_fix("unreadable GPS data")

        if not isinstance(fix, dict) or fix.get("lat") is None or fix.get("lon") is None:
            return self._reject_fix("fix has no latitude/longitude")

        fix_ts = _parse_phone_timestamp(fix.get("phone_time")) if _parse_phone_timestamp is not None else None
        if fix_ts is None and fix.get("fix_time") is not None:
            try:
                fix_ts = float(fix["fix_time"])
            except (ValueError, TypeError):
                fix_ts = None

        if fix_ts is not None and (fix_ts - now_epoch) > MAX_FUTURE_SKEW_SEC:
            return self._reject_fix(
                f"fix is {fix_ts - now_epoch:.1f}s in the FUTURE (phone clock ahead of laptop?)", fix)

        if age is None:
            ref_ts = fix_ts if fix_ts is not None else fix.get("received_at", fix.get("timestamp"))
            age = (now_epoch - float(ref_ts)) if ref_ts is not None else 0.0

        if age is None:
            return self._reject_fix("fix age unknown", fix)
        if float(age) < -MAX_FUTURE_SKEW_SEC:
            return self._reject_fix("fix timestamp is in the future (check phone clock)", fix, age)
        if float(age) > MAX_FIX_AGE_SEC:
            if float(age) > 30.0:
                rx = fix.get("received_at")
                try:
                    since_rx = (now_epoch - float(rx)) if rx is not None else None
                except (TypeError, ValueError):
                    since_rx = None
                if since_rx is not None and since_rx > 5.0:
                    return self._reject_fix(
                        f"NO new GPS fix received for {since_rx:.0f}s - the phone is not sending (check Traccar)",
                        fix, age)
                return self._reject_fix(
                    f"fix is OLD ({float(age):.0f}s) - phone is uploading saved locations (Traccar backlog)", fix, age)
            return self._reject_fix(f"fix too old ({float(age):.1f}s > {MAX_FIX_AGE_SEC:.0f}s)", fix, age)

        acc = fix.get("accuracy")
        if acc is None:
            return self._reject_fix("fix has no accuracy value", fix, age)
        acc_f = float(acc)
        if acc_f > acc_limit:
            return self._reject_fix(f"accuracy {acc_f:.1f} m is worse than the {acc_limit:.0f} m limit", fix, age)

        if fix_ts is not None:
            if self.nav_active and self._newest_phone_ts is not None and fix_ts < self._newest_phone_ts:
                return self._reject_fix("fix is older than one already used (out of order)", fix, age)

        # If a valid fix in the last 5 s was more than 2x better, keep the good one
        if recent_good:
            best_acc = min(r[2] for r in recent_good)
            if acc_f > (WORSE_ACCURACY_MULTIPLIER * best_acc) and (acc_f - best_acc) >= WORSE_ACCURACY_MIN_DELTA_M:
                return self._reject_fix(
                    f"accuracy {acc_f:.1f} m is much worse than a fix {best_acc:.1f} m from the last 5 s", fix, age)

        if fix_ts is not None and (self._newest_phone_ts is None or fix_ts > self._newest_phone_ts):
            self._newest_phone_ts = fix_ts

        eff_ts = fix_ts if fix_ts is not None else (now_epoch - float(age))
        # Avoid duplicating identical fix objects across rapid calls
        if not recent_good or recent_good[-1][3] is not loc or abs(recent_good[-1][2] - acc_f) > 1e-6:
            self._recent_valid_fixes.append((now_epoch, eff_ts, acc_f, loc))

        self.last_reject_reason = None
        return True, None

    def select_best_recent_fix(self, loc, for_start=False):
        """
        Validate `loc` and return the best valid fix from the last 5 s when a new fix is
        missing, > max_acc, or > 2x worse than a recent valid fix.
        """
        import time as _time

        valid, _err = self.validate_gps_fix(loc, for_start=for_start)
        now_epoch = _time.time()
        acc_limit = self.start_max_accuracy_m if for_start else self.max_fix_accuracy_m
        recent_good = self._prune_recent_valid_fixes(now_epoch, max_acc=acc_limit)
        if valid:
            return loc
        if recent_good:
            best = min(recent_good, key=lambda r: (r[2], -(r[1] or 0.0)))
            return best[3]
        return loc

    def check_navigation_geofence(self, loc):
        """
        Hysteresis geofence monitor during active campus navigation.
        Stops only when outside (boundary + 15 m) for 3 consecutive valid fixes.
        Returns an announcement string if navigation stopped (or None otherwise).
        """
        if not self.nav_active:
            return None

        valid, _err = self.validate_gps_fix(loc)
        if not valid:
            return None

        if isinstance(loc, dict):
            fix = loc
        elif hasattr(loc, "fix"):
            fix = loc.fix
        else:
            fix = loc[0]

        fix_key = (fix.get("received_at"), fix.get("phone_time"))
        if fix_key != (None, None) and fix_key == self._last_checked_fix_key:
            return None
        self._last_checked_fix_key = fix_key

        lat = float(fix["lat"])
        lon = float(fix["lon"])
        if self.is_outside_stop_geofence(lat, lon):
            self.outside_streak += 1
            if self.outside_streak >= GEOFENCE_STOP_CONSECUTIVE_FIXES:
                self.nav_active = False
                self.outside_streak = 0
                cname = getattr(self, "campus_display_name", None) or "Siddaganga Mutt"
                return f"You have left {cname}. Navigation stopped."
        else:
            self.outside_streak = 0

        return None

    def stop_navigation(self):
        """Reset active navigation state."""
        self.nav_active = False
        self.outside_streak = 0
        self._last_checked_fix_key = None
        self._newest_phone_ts = None
        self._recent_valid_fixes = []

    def _resolve_destination(self, destination_name):
        """Resolve spoken destination query to a campus building or landmark."""
        all_targets = {**getattr(self, "landmarks", {}), **(self.destinations or {})}
        if not all_targets:
            return None
        query = " ".join(str(destination_name).lower().strip().split())
        if not query:
            return None

        # Exact match (case-insensitive)
        for name, info in all_targets.items():
            if name.lower() == query:
                return info

        # Partial / substring match (prefer highest token overlap / shortest match)
        matches = [info for name, info in all_targets.items() if query in name.lower()]
        if matches:
            matches.sort(key=lambda d: len(d["name"]))
            return matches[0]

        # Word overlap fallback
        q_words = set(query.split())
        best_info = None
        best_overlap = 0
        for name, info in all_targets.items():
            n_words = set(name.lower().split())
            overlap = len(q_words & n_words)
            if overlap > best_overlap:
                best_overlap = overlap
                best_info = info
        if best_overlap > 0:
            return best_info

        # Fuzzy match
        names = list(all_targets.keys())
        close = difflib.get_close_matches(query, [n.lower() for n in names], n=1, cutoff=0.55)
        if close:
            for name, info in all_targets.items():
                if name.lower() == close[0]:
                    return info

        return None

    def _snap_to_nearest_edge(self, lat, lon):
        """Snap (lat, lon) to the exact nearest point on any edge in self.graph."""
        if not self.graph or len(self.graph.edges) == 0:
            return None

        target_pt = Point(float(lon), float(lat))
        best = None
        for u, v, k, d in self.graph.edges(keys=True, data=True):
            ux, uy = self.graph.nodes[u]["x"], self.graph.nodes[u]["y"]
            vx, vy = self.graph.nodes[v]["x"], self.graph.nodes[v]["y"]
            geom = d.get("geometry") or LineString([(ux, uy), (vx, vy)])
            pt, _ = nearest_points(geom, target_pt)
            dist_m = self.haversine(lat, lon, pt.y, pt.x)
            if best is None or dist_m < best["dist_m"]:
                frac = float(geom.project(pt, normalized=True))
                # Ensure frac=0 corresponds to node u and frac=1 corresponds to node v
                c0 = geom.coords[0]
                c1 = geom.coords[-1]
                if self.haversine(uy, ux, c1[1], c1[0]) < self.haversine(uy, ux, c0[1], c0[0]):
                    frac = 1.0 - frac
                best = {
                    "dist_m": dist_m,
                    "u": u,
                    "v": v,
                    "k": k,
                    "lat": float(pt.y),
                    "lon": float(pt.x),
                    "frac": max(0.0, min(1.0, frac)),
                    "data": d,
                }
        return best

    @staticmethod
    def normalize_place_name(name):
        """Normalize ALL-CAPS or lowercase OSM names into readable Title Case."""
        if not name:
            return ""
        s = " ".join(str(name).strip().split())
        if s.isupper() or s.islower():
            return s.title()
        return s

    @staticmethod
    def _slice_linestring_coords(coords_uv, line_uv, d0, d1):
        """Return ordered (lon, lat) vertices along coords_uv between line distances d0 and d1."""
        reverse = d0 > d1
        lo, hi = (d1, d0) if reverse else (d0, d1)
        p_lo = line_uv.interpolate(lo)
        p_hi = line_uv.interpolate(hi)
        sub = [(float(p_lo.x), float(p_lo.y))]
        cum = 0.0
        for c_a, c_b in zip(coords_uv[:-1], coords_uv[1:]):
            cum += math.hypot(c_b[0] - c_a[0], c_b[1] - c_a[1])
            if lo < cum < hi:
                pt = (float(c_b[0]), float(c_b[1]))
                if pt != sub[-1]:
                    sub.append(pt)
        end_pt = (float(p_hi.x), float(p_hi.y))
        if end_pt != sub[-1]:
            sub.append(end_pt)
        if len(sub) < 2:
            sub = [sub[0], end_pt]
        if reverse:
            sub.reverse()
        return sub

    def _edge_coords_uv(self, u, v, data):
        """Return (coords_uv, LineString) oriented from node u to node v."""
        ux, uy = float(self.graph.nodes[u]["x"]), float(self.graph.nodes[u]["y"])
        vx, vy = float(self.graph.nodes[v]["x"]), float(self.graph.nodes[v]["y"])
        raw_geom = data.get("geometry")
        if raw_geom is not None and len(raw_geom.coords) >= 2:
            coords_uv = [(float(x), float(y)) for x, y in raw_geom.coords]
            if self.haversine(uy, ux, coords_uv[-1][1], coords_uv[-1][0]) < self.haversine(uy, ux, coords_uv[0][1], coords_uv[0][0]):
                coords_uv.reverse()
        else:
            coords_uv = [(ux, uy), (vx, vy)]
        return coords_uv, LineString(coords_uv)

    def _polyline_haversine_m(self, coords_lonlat):
        return sum(
            self.haversine(a[1], a[0], b[1], b[0])
            for a, b in zip(coords_lonlat[:-1], coords_lonlat[1:])
        )

    def calculate_route_details(
        self,
        start_lat,
        start_lon,
        destination_name,
        step_length=DEFAULT_STEP_LENGTH_M,
        target_coords=None,
        spoken_name=None,
        user_heading=None,
        is_water=None,
    ):
        """Compute local campus shortest path with road penalties and final entrance leg."""
        if not self.graph or len(self.graph.nodes) == 0:
            raise RuntimeError("Campus graph is not loaded.")

        if target_coords is not None:
            resolved = self._resolve_destination(destination_name) or {}
            dest = {
                "name": destination_name,
                "lat": float(target_coords[0]),
                "lon": float(target_coords[1]),
                "has_entrance": True,
                "is_water": bool(is_water) if is_water is not None else bool(resolved.get("is_water", False)),
            }
        else:
            dest = self._resolve_destination(destination_name)
            if dest is None:
                return None
            if is_water is not None:
                dest = dict(dest)
                dest["is_water"] = bool(is_water)

        display_name = spoken_name or self.normalize_place_name(dest["name"])
        dest_is_water = bool(dest.get("is_water", False))
        step_length = float(step_length) if step_length and step_length > 0 else DEFAULT_STEP_LENGTH_M

        start_snap = self._snap_to_nearest_edge(start_lat, start_lon)
        end_snap = self._snap_to_nearest_edge(dest["lat"], dest["lon"])
        if start_snap is None or end_snap is None:
            return None

        g_tmp = self.graph.copy()
        start_vnode = -1
        end_vnode = -2
        g_tmp.add_node(start_vnode, y=start_snap["lat"], x=start_snap["lon"])
        g_tmp.add_node(end_vnode, y=end_snap["lat"], x=end_snap["lon"])

        def _connect_virtual(vnode, snap, is_start):
            d = snap["data"]
            u, v = snap["u"], snap["v"]
            pen = float(d.get("road_penalty", 1.0))
            base = {"highway": d.get("highway"), "name": d.get("name"), "road_penalty": pen}
            coords_uv, line_uv = self._edge_coords_uv(u, v, d)
            snap_d = line_uv.project(Point(float(snap["lon"]), float(snap["lat"])))

            for nbr, nbr_d in ((u, 0.0), (v, line_uv.length)):
                d_from, d_to = (snap_d, nbr_d) if is_start else (nbr_d, snap_d)
                sub_coords = self._slice_linestring_coords(coords_uv, line_uv, d_from, d_to)
                seg_m = max(0.01, self._polyline_haversine_m(sub_coords))
                edge_u, edge_v = (vnode, nbr) if is_start else (nbr, vnode)
                g_tmp.add_edge(edge_u, edge_v, length=seg_m, safe_weight=seg_m * pen, geometry=LineString(sub_coords), **base)

        _connect_virtual(start_vnode, start_snap, is_start=True)
        _connect_virtual(end_vnode, end_snap, is_start=False)

        if (start_snap["u"], start_snap["v"]) == (end_snap["u"], end_snap["v"]) or (
            start_snap["u"], start_snap["v"]
        ) == (end_snap["v"], end_snap["u"]):
            d_same = start_snap["data"]
            coords_uv, line_uv = self._edge_coords_uv(start_snap["u"], start_snap["v"], d_same)
            d1 = line_uv.project(Point(float(start_snap["lon"]), float(start_snap["lat"])))
            d2 = line_uv.project(Point(float(end_snap["lon"]), float(end_snap["lat"])))
            direct_coords = self._slice_linestring_coords(coords_uv, line_uv, d1, d2)
            direct_m = max(0.01, self._polyline_haversine_m(direct_coords))
            pen = float(d_same.get("road_penalty", 1.0))
            g_tmp.add_edge(
                start_vnode,
                end_vnode,
                length=direct_m,
                safe_weight=direct_m * pen,
                highway=d_same.get("highway"),
                name=d_same.get("name"),
                road_penalty=pen,
                geometry=LineString(direct_coords),
            )

        path = ox.shortest_path(g_tmp, start_vnode, end_vnode, weight="safe_weight")
        if not path or len(path) < 2:
            return None

        segments = []
        polyline_coords = []
        total_road_m = 0.0
        for a, b in zip(path[:-1], path[1:]):
            edge_d = min(g_tmp.get_edge_data(a, b).values(), key=lambda x: x.get("safe_weight", 1e9))
            seg_len = float(edge_d.get("length", 0.0))
            total_road_m += seg_len
            a_lat, a_lon = float(g_tmp.nodes[a]["y"]), float(g_tmp.nodes[a]["x"])
            b_lat, b_lon = float(g_tmp.nodes[b]["y"]), float(g_tmp.nodes[b]["x"])

            geom = edge_d.get("geometry")
            if geom is not None and len(geom.coords) >= 2:
                pts_lonlat = list(geom.coords)
                if self.haversine(a_lat, a_lon, pts_lonlat[-1][1], pts_lonlat[-1][0]) < self.haversine(a_lat, a_lon, pts_lonlat[0][1], pts_lonlat[0][0]):
                    pts_lonlat = list(reversed(pts_lonlat))
                pts_latlon = [(float(y), float(x)) for x, y in pts_lonlat]
            else:
                pts_latlon = [(a_lat, a_lon), (b_lat, b_lon)]

            if not polyline_coords:
                polyline_coords.extend(pts_latlon)
            else:
                polyline_coords.extend(pts_latlon[1:])

            seg_bearing = self.bearing(a_lat, a_lon, b_lat, b_lon) if (a_lat, a_lon) != (b_lat, b_lon) else 0.0
            entry_bearing = (
                self.bearing(pts_latlon[0][0], pts_latlon[0][1], pts_latlon[1][0], pts_latlon[1][1])
                if len(pts_latlon) >= 2 and pts_latlon[0] != pts_latlon[1]
                else seg_bearing
            )
            exit_bearing = (
                self.bearing(pts_latlon[-2][0], pts_latlon[-2][1], pts_latlon[-1][0], pts_latlon[-1][1])
                if len(pts_latlon) >= 2 and pts_latlon[-2] != pts_latlon[-1]
                else seg_bearing
            )

            segments.append({
                "from_node": a,
                "to_node": b,
                "from_coords": (a_lat, a_lon),
                "to_coords": (b_lat, b_lon),
                "name": edge_d.get("name") or "Unnamed",
                "highway": edge_d.get("highway"),
                "length_m": seg_len,
                "penalty": float(edge_d.get("road_penalty", 1.0)),
                "bearing": seg_bearing,
                "entry_bearing": entry_bearing,
                "exit_bearing": exit_bearing,
            })

        # Add the leg from the user's real position to the nearest mapped path. Without it the
        # route starts ON the road: walking to the road looks "off-route" (false Recalculating)
        # and every step count / turn distance is short by the user-to-road distance.
        approach_m = float(start_snap.get("dist_m") or 0.0)
        if approach_m >= APPROACH_MIN_M and segments:
            a_lat, a_lon = float(start_lat), float(start_lon)
            b_lat, b_lon = float(start_snap["lat"]), float(start_snap["lon"])
            appr_bearing = self.bearing(a_lat, a_lon, b_lat, b_lon)
            segments.insert(0, {
                "from_node": "start",
                "to_node": start_vnode,
                "from_coords": (a_lat, a_lon),
                "to_coords": (b_lat, b_lon),
                "name": "Unnamed",
                "highway": "approach",
                "length_m": approach_m,
                "penalty": 1.0,
                "bearing": appr_bearing,
                "entry_bearing": appr_bearing,
                "exit_bearing": appr_bearing,
                "is_approach": True,
            })
            polyline_coords.insert(0, (a_lat, a_lon))
            total_road_m += approach_m

        # Build concise walking instructions grouped by road name / turn angle
        instructions = []
        if segments:
            cur_name = segments[0]["name"]
            cur_len = 0.0
            cur_bearing = segments[0]["bearing"]
            prev_bearing = None

            for idx, seg in enumerate(segments):
                angle_diff = (seg["bearing"] - cur_bearing + 180.0) % 360.0 - 180.0
                same_road = (seg["name"] == cur_name) and (abs(angle_diff) < 30.0)
                if idx > 0 and not same_road:
                    steps = max(1, int(round(cur_len / step_length)))
                    step_word = "step" if steps == 1 else "steps"
                    clean_road = self.normalize_place_name(cur_name) if cur_name != "Unnamed" else ""
                    road_label = f" along {clean_road}" if clean_road else ""
                    if prev_bearing is None:
                        instructions.append(f"Walk {steps} {step_word}{road_label}.")
                    else:
                        turn = self.get_clock_direction(prev_bearing, cur_bearing)
                        if turn == "straight ahead":
                            instructions.append(f"Continue straight {steps} {step_word}{road_label}.")
                        else:
                            instructions.append(f"Turn {turn} and walk {steps} {step_word}{road_label}.")
                    prev_bearing = cur_bearing
                    cur_name = seg["name"]
                    cur_len = seg["length_m"]
                    cur_bearing = seg["bearing"]
                else:
                    cur_len += seg["length_m"]
                    if cur_len > 0:
                        cur_bearing = seg["bearing"]

            if cur_len > 0:
                steps = max(1, int(round(cur_len / step_length)))
                step_word = "step" if steps == 1 else "steps"
                clean_road = self.normalize_place_name(cur_name) if cur_name != "Unnamed" else ""
                road_label = f" along {clean_road}" if clean_road else ""
                if prev_bearing is None:
                    instructions.append(f"Walk {steps} {step_word}{road_label}.")
                else:
                    turn = self.get_clock_direction(prev_bearing, cur_bearing)
                    if turn == "straight ahead":
                        instructions.append(f"Continue straight {steps} {step_word}{road_label}.")
                    else:
                        instructions.append(f"Turn {turn} and walk {steps} {step_word}{road_label}.")

        if dest_is_water:
            # For natural=water features, target strictly the nearest road point — never guide across open ground
            target_lat = end_snap["lat"]
            target_lon = end_snap["lon"]
            last_leg_m = 0.0
            last_leg_bearing = 0.0
            last_leg_msg = None
            instructions.append(
                f"You are near {display_name}. Caution: water tank ahead. Stop here."
            )
        else:
            # Final leg from nearest network point to building entrance / centroid
            target_lat = dest["lat"]
            target_lon = dest["lon"]
            last_leg_m = float(end_snap["dist_m"])
            last_leg_bearing = self.bearing(end_snap["lat"], end_snap["lon"], dest["lat"], dest["lon"]) if last_leg_m > 0.0 else 0.0
            arrival_bearing = (
                float(user_heading)
                if user_heading is not None
                else (segments[-1]["exit_bearing"] if segments else last_leg_bearing)
            )

            if last_leg_m > LAST_LEG_WARN_M:
                print(
                    f"[Route Optimizer WARNING] Last leg to '{display_name}' is {last_leg_m:.1f} m (> {LAST_LEG_WARN_M:.0f} m)."
                )

            last_steps = int(round(last_leg_m / step_length))
            if last_leg_m < 0.5 or last_steps == 0:
                last_leg_msg = f"{display_name} entrance is right in front of you."
            else:
                rel_dir = self.get_relative_direction(arrival_bearing, last_leg_bearing)
                step_word = "step" if last_steps == 1 else "steps"
                last_leg_msg = f"{display_name} entrance, {last_steps} {step_word} {rel_dir}."

            instructions.append(last_leg_msg)

        return {
            "destination": display_name,
            "osm_name": dest["name"],
            "has_entrance": dest["has_entrance"],
            "is_water": dest_is_water,
            "target_lat": target_lat,
            "target_lon": target_lon,
            "network_end_lat": end_snap["lat"],
            "network_end_lon": end_snap["lon"],
            "road_distance_m": total_road_m,
            "approach_m": approach_m if approach_m >= APPROACH_MIN_M else 0.0,
            "last_leg_m": last_leg_m,
            "last_leg_bearing": last_leg_bearing,
            "last_leg_instruction": last_leg_msg,
            "segments": segments,
            "polyline_coords": polyline_coords,
            "instructions": instructions,
        }

    def start_campus_navigation(self, loc, destination_name, step_length=DEFAULT_STEP_LENGTH_M):
        """
        Validate GPS fix + start geofence (boundary - 10 m) and compute local route.
        Returns a list of spoken instructions or an error message string.
        """
        best_loc = self.select_best_recent_fix(loc, for_start=True)
        valid, err = self.validate_gps_fix(best_loc, for_start=True)
        if not valid:
            return err

        fix = best_loc.fix if hasattr(best_loc, "fix") else (best_loc if isinstance(best_loc, dict) else best_loc[0])
        start_lat = float(fix["lat"])
        start_lon = float(fix["lon"])

        if not self.is_inside_start_geofence(start_lat, start_lon):
            return self.format_outside_geofence_message(start_lat, start_lon)

        res = self.calculate_route_to_place(
            start_lat,
            start_lon,
            destination_name,
            step_length=step_length,
            check_geofence=False,
        )
        if isinstance(res, list) and res and not res[0].startswith("Destination '"):
            self.nav_active = True
            self.outside_streak = 0
            self._last_checked_fix_key = (fix.get("received_at"), fix.get("phone_time"))
        return res

    def calculate_route_to_place(
        self,
        start_lat,
        start_lon,
        destination_name,
        step_length=DEFAULT_STEP_LENGTH_M,
        check_geofence=True,
    ):
        """Calculate a local campus-only walking route on siddaganga.osm."""
        if not self.graph or len(self.graph.nodes) == 0:
            return ["Campus map is not loaded."]

        if check_geofence and not self.is_inside_start_geofence(start_lat, start_lon):
            return [self.format_outside_geofence_message(start_lat, start_lon)]

        details = self.calculate_route_details(start_lat, start_lon, destination_name, step_length=step_length)
        if details is None:
            return [f"Destination '{destination_name}' was not found inside Siddaganga Mutt."]

        return details["instructions"]

    def get_map_center(self):
        """Return geographic center of the loaded campus graph (display/reference only)."""
        if not self.graph or len(self.graph.nodes) == 0:
            return 13.3215, 77.1482
        lats = [data["y"] for _node, data in self.graph.nodes(data=True)]
        lons = [data["x"] for _node, data in self.graph.nodes(data=True)]
        return sum(lats) / len(lats), sum(lons) / len(lons)

    def get_clock_direction(self, bearing_before, bearing_after):
        """Convert absolute bearings into clock-face turn direction (12 o'clock = straight ahead)."""
        turn_angle = (bearing_after - bearing_before) % 360.0
        if turn_angle > 180.0:
            turn_angle -= 360.0
        clock = int(round(turn_angle / 30.0))
        if clock == 0:
            return "straight ahead"
        if clock > 0:
            return f"to your {clock} o'clock"
        return f"to your {12 + clock} o'clock"

    def get_relative_direction(self, heading_bearing, target_bearing):
        """Return natural pedestrian direction ('straight ahead', 'to your left', 'to your right', 'behind you')."""
        delta = (target_bearing - heading_bearing + 180.0) % 360.0 - 180.0
        if -30.0 <= delta <= 30.0:
            return "straight ahead"
        if -150.0 <= delta < -30.0:
            return "to your left"
        if 30.0 < delta <= 150.0:
            return "to your right"
        return "behind you"

    @staticmethod
    def bearing(lat1, lon1, lat2, lon2):
        """Compass bearing in degrees [0, 360) from (lat1, lon1) to (lat2, lon2)."""
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dl = math.radians(lon2 - lon1)
        y = math.sin(dl) * math.cos(p2)
        x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
        return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0

    @staticmethod
    def haversine(lat1, lon1, lat2, lon2):
        """Great-circle distance in meters between two WGS84 points."""
        r = 6371000.0
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        delta_phi = math.radians(lat2 - lat1)
        delta_lambda = math.radians(lon2 - lon1)
        a = (
            math.sin(delta_phi / 2.0) ** 2
            + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
        )
        return r * 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
