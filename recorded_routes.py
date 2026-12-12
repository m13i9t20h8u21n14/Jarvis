"""
Recorded routes ("teach and repeat").

A sighted helper walks a route once (tools/record_route.py records the GPS track plus
typed landmarks). Afterwards the navigator follows that exact walked path instead of the
thin OpenStreetMap road network whenever the user is close to it.

A route recorded A -> B is also usable in reverse (B -> A) when its start is a known place.

The navigator only needs `build_route_details()`, which returns the same dictionary shape
as RouteOptimizer.calculate_route_details(), so turn cues, step counts, off-route
detection, the audio beacon and arrival logic all work unchanged.

File layout:  routes/<campus_key>/<from>__to__<to>.json
"""

import json
import math
import os
import re
import time

ROUTE_FILE_VERSION = 1
JOIN_RADIUS_M = 25.0           # use a recorded route only if the user is this close to it
APPROACH_MIN_M = 3.0           # add a short "walk to the path" leg when farther than this
DEFAULT_MAX_ACCURACY_M = 20.0  # recorded fixes worse than this are dropped when cleaning
MIN_SPACING_M = 2.0            # thin points closer together than this
MAX_WALK_SPEED_MPS = 3.0       # a jump faster than this is a GPS glitch
JUMP_MIN_M = 12.0              # ... but only when the jump is at least this long
SMOOTH_WINDOW = 3              # moving average window (points)
SIMPLIFY_TOLERANCE_M = 3.0     # Ramer-Douglas-Peucker tolerance
MIN_ROUTE_LENGTH_M = 10.0


# ---------------------------------------------------------------------------
# Small geometry helpers (kept local so this module has no heavy imports)
# ---------------------------------------------------------------------------

def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def _meters_per_deg(ref_lat):
    m_lat = 111132.92 - 559.82 * math.cos(2 * math.radians(ref_lat))
    m_lon = 111412.84 * math.cos(math.radians(ref_lat))
    return m_lat, m_lon


def polyline_length_m(coords):
    return sum(haversine_m(a[0], a[1], b[0], b[1]) for a, b in zip(coords[:-1], coords[1:]))


def _perp_dist_m(pt, start, end, m_lat, m_lon):
    ax, ay = start[1] * m_lon, start[0] * m_lat
    bx, by = end[1] * m_lon, end[0] * m_lat
    px, py = pt[1] * m_lon, pt[0] * m_lat
    dx, dy = bx - ax, by - ay
    len2 = dx * dx + dy * dy
    if len2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def simplify_rdp(coords, tolerance_m=SIMPLIFY_TOLERANCE_M):
    """Ramer-Douglas-Peucker simplification of [(lat, lon), ...] (iterative, metric tolerance)."""
    pts = [(float(a), float(b)) for a, b in coords]
    if len(pts) <= 2:
        return pts
    m_lat, m_lon = _meters_per_deg(sum(p[0] for p in pts) / len(pts))
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i0, i1 = stack.pop()
        best_d, best_i = -1.0, None
        for i in range(i0 + 1, i1):
            d = _perp_dist_m(pts[i], pts[i0], pts[i1], m_lat, m_lon)
            if d > best_d:
                best_d, best_i = d, i
        if best_i is not None and best_d > tolerance_m:
            keep[best_i] = True
            stack.append((i0, best_i))
            stack.append((best_i, i1))
    return [p for p, k in zip(pts, keep) if k]


def _project(coords, lat, lon):
    """Return (cross_track_m, progress_m, seg_idx, t, cum_m) of (lat, lon) onto polyline coords."""
    m_lat, m_lon = _meters_per_deg(sum(c[0] for c in coords) / len(coords))
    xy = [((c[1]) * m_lon, (c[0]) * m_lat) for c in coords]
    cum = [0.0]
    for (ax, ay), (bx, by) in zip(xy[:-1], xy[1:]):
        cum.append(cum[-1] + math.hypot(bx - ax, by - ay))
    px, py = lon * m_lon, lat * m_lat
    best = (float("inf"), 0.0, 0, 0.0)
    for i in range(len(xy) - 1):
        (ax, ay), (bx, by) = xy[i], xy[i + 1]
        dx, dy = bx - ax, by - ay
        len2 = dx * dx + dy * dy
        t = 0.0 if len2 <= 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
        d = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
        if d < best[0]:
            best = (d, cum[i] + t * math.sqrt(len2), i, t)
    return best[0], best[1], best[2], best[3], cum


# ---------------------------------------------------------------------------
# Names and files
# ---------------------------------------------------------------------------

def normalize_place(name):
    s = " ".join(str(name or "").strip().lower().split())
    if s.startswith("the "):
        s = s[4:]
    return s


def _slug(name):
    s = re.sub(r"[^a-z0-9]+", "_", normalize_place(name)).strip("_")
    return s or "place"


def route_filename(from_name, to_name):
    return f"{_slug(from_name)}__to__{_slug(to_name)}.json"


def routes_dir_for_campus(campus_key, base_dir=None):
    root = os.path.abspath(base_dir) if base_dir else os.path.dirname(os.path.abspath(__file__))
    return os.path.join(root, "routes", str(campus_key))


def save_recorded_route(routes_dir, from_name, to_name, points, landmarks=None, meta=None):
    """
    Save a raw recorded route. points: [{'lat','lon','acc','t'}] (t = seconds from start).
    landmarks: [{'name','lat','lon'}]. Returns the saved file path (an existing file is kept as .bak).
    """
    os.makedirs(routes_dir, exist_ok=True)
    path = os.path.join(routes_dir, route_filename(from_name, to_name))
    data = {
        "version": ROUTE_FILE_VERSION,
        "from": str(from_name),
        "to": str(to_name),
        "recorded_on": time.strftime("%Y-%m-%d"),
        "points": [
            {
                "lat": round(float(p["lat"]), 7),
                "lon": round(float(p["lon"]), 7),
                "acc": None if p.get("acc") is None else round(float(p["acc"]), 1),
                "t": None if p.get("t") is None else round(float(p["t"]), 1),
            }
            for p in points
        ],
        "landmarks": [
            {"name": str(l["name"]), "lat": round(float(l["lat"]), 7), "lon": round(float(l["lon"]), 7)}
            for l in (landmarks or [])
        ],
        "meta": dict(meta or {}),
    }
    if os.path.exists(path):
        os.replace(path, path + ".bak")
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------
# Track cleaning
# ---------------------------------------------------------------------------

def clean_track(points, max_accuracy_m=DEFAULT_MAX_ACCURACY_M, simplify_m=SIMPLIFY_TOLERANCE_M):
    """
    Turn noisy recorded fixes into a clean walking line [(lat, lon), ...]:
    drop weak fixes and glitch jumps, thin, smooth, then straighten (RDP).
    Start and end points are kept exactly where the helper stood.
    """
    good = []
    for p in points or []:
        try:
            lat, lon = float(p["lat"]), float(p["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        acc = p.get("acc")
        if acc is not None and float(acc) > float(max_accuracy_m):
            continue
        t = p.get("t")
        if good:
            plat, plon, pt = good[-1]
            d = haversine_m(plat, plon, lat, lon)
            if t is not None and pt is not None and d >= JUMP_MIN_M:
                dt = max(0.1, float(t) - float(pt))
                if d / dt > MAX_WALK_SPEED_MPS:
                    continue
            if d < MIN_SPACING_M:
                continue
        good.append((lat, lon, None if t is None else float(t)))

    coords = [(a, b) for a, b, _t in good]
    if len(coords) < 2:
        return coords

    half = SMOOTH_WINDOW // 2
    smooth = [coords[0]]
    for i in range(1, len(coords) - 1):
        lo, hi = max(0, i - half), min(len(coords), i + half + 1)
        win = coords[lo:hi]
        smooth.append((sum(c[0] for c in win) / len(win), sum(c[1] for c in win) / len(win)))
    smooth.append(coords[-1])
    return simplify_rdp(smooth, tolerance_m=simplify_m)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

class RecordedRoute:
    def __init__(self, from_name, to_name, coords, landmarks=None, path=None, reversed_=False):
        self.from_name = str(from_name)
        self.to_name = str(to_name)
        self.coords = [(float(a), float(b)) for a, b in coords]
        self.landmarks = list(landmarks or [])
        self.path = path
        self.is_reversed = bool(reversed_)
        self.length_m = polyline_length_m(self.coords) if len(self.coords) >= 2 else 0.0

    @property
    def label(self):
        arrow = f"{self.from_name} -> {self.to_name}"
        return arrow + (" (recorded the other way)" if self.is_reversed else "")

    def reversed(self):
        return RecordedRoute(
            self.to_name, self.from_name, list(reversed(self.coords)),
            landmarks=self.landmarks, path=self.path, reversed_=not self.is_reversed,
        )

    @classmethod
    def from_file(cls, path, max_accuracy_m=DEFAULT_MAX_ACCURACY_M):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        max_acc = float((data.get("meta") or {}).get("max_accuracy_m", max_accuracy_m))
        coords = clean_track(data.get("points") or [], max_accuracy_m=max_acc)
        return cls(data.get("from", "start"), data.get("to", "end"), coords, data.get("landmarks") or [], path=path)


def _dest_names(dest):
    names = set()
    for key in ("spoken_name", "osm_name", "name"):
        if dest.get(key):
            names.add(normalize_place(dest[key]))
    for alias in dest.get("aliases") or []:
        names.add(normalize_place(alias))
    names.discard("")
    return names


def build_route_details(route, lat, lon, dest, step_length=0.75):
    """
    Build a RouteOptimizer-compatible route_details dict that follows `route` from the point
    nearest the user (lat, lon) to the end of the recorded track. Returns None if the user is
    farther than JOIN_RADIUS_M from the track.
    """
    coords = route.coords
    if len(coords) < 2:
        return None
    cross_m, prog_m, seg_i, t, _cum = _project(coords, float(lat), float(lon))
    if cross_m > JOIN_RADIUS_M:
        return None

    a, b = coords[seg_i], coords[seg_i + 1]
    join = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
    rest = [join] + list(coords[seg_i + 1:])
    approach_m = 0.0
    if cross_m >= APPROACH_MIN_M:
        rest = [(float(lat), float(lon))] + rest
        approach_m = cross_m

    poly = [rest[0]]
    for p in rest[1:]:
        if haversine_m(poly[-1][0], poly[-1][1], p[0], p[1]) >= 0.5:
            poly.append(p)
    if len(poly) < 2:
        poly = [rest[0], coords[-1]]

    segments = []
    for i, (p, q) in enumerate(zip(poly[:-1], poly[1:])):
        brg = bearing_deg(p[0], p[1], q[0], q[1])
        seg = {
            "from_node": f"rec_{i}",
            "to_node": f"rec_{i + 1}",
            "from_coords": p,
            "to_coords": q,
            "name": "Unnamed",
            "highway": "recorded",
            "length_m": haversine_m(p[0], p[1], q[0], q[1]),
            "penalty": 1.0,
            "bearing": brg,
            "entry_bearing": brg,
            "exit_bearing": brg,
        }
        if i == 0 and approach_m > 0.0:
            seg["highway"] = "approach"
            seg["is_approach"] = True
        segments.append(seg)

    end_lat, end_lon = poly[-1]
    total_m = sum(s["length_m"] for s in segments)
    display = dest.get("spoken_name") or route.to_name
    return {
        "destination": display,
        "osm_name": dest.get("osm_name", display),
        "has_entrance": True,
        "is_water": bool(dest.get("is_water", False)),
        "target_lat": end_lat,
        "target_lon": end_lon,
        "network_end_lat": end_lat,
        "network_end_lon": end_lon,
        "road_distance_m": total_m,
        "approach_m": approach_m,
        "last_leg_m": 0.0,
        "last_leg_bearing": 0.0,
        "last_leg_instruction": f"{display} entrance is right in front of you.",
        "segments": segments,
        "polyline_coords": poly,
        "instructions": [],
        "recorded_route": route.label,
        "recorded_route_file": route.path,
        "recorded_route_reversed": route.is_reversed,
        "join_distance_m": cross_m,
        "skipped_m": prog_m,
    }


class RecordedRouteStore:
    """Loads every recorded route for one campus and picks the best one for a destination."""

    def __init__(self, routes_dir, max_accuracy_m=DEFAULT_MAX_ACCURACY_M, verbose=True):
        self.routes_dir = routes_dir
        self.max_accuracy_m = float(max_accuracy_m)
        self.verbose = verbose
        self.routes = []
        self.errors = []
        self.reload()

    def reload(self):
        self.routes, self.errors = [], []
        if not self.routes_dir or not os.path.isdir(self.routes_dir):
            return self
        for fname in sorted(os.listdir(self.routes_dir)):
            if not fname.endswith(".json"):
                continue
            path = os.path.join(self.routes_dir, fname)
            try:
                route = RecordedRoute.from_file(path, max_accuracy_m=self.max_accuracy_m)
            except Exception as exc:  # a broken file must never stop Jarvis
                self.errors.append(f"{fname}: {exc}")
                continue
            if len(route.coords) < 2 or route.length_m < MIN_ROUTE_LENGTH_M:
                self.errors.append(f"{fname}: too short after cleaning ({route.length_m:.0f} m)")
                continue
            self.routes.append(route)
        if self.verbose and (self.routes or self.errors):
            print(f"[Recorded Routes] {len(self.routes)} route(s) loaded from {self.routes_dir}")
            for err in self.errors:
                print(f"[Recorded Routes] Skipped {err}")
        return self

    def __len__(self):
        return len(self.routes)

    def candidates_for(self, dest):
        """Recorded routes that end at dest (forward) or start at dest (used in reverse)."""
        names = _dest_names(dest or {})
        out = []
        for r in self.routes:
            if normalize_place(r.to_name) in names:
                out.append(r)
            elif normalize_place(r.from_name) in names:
                out.append(r.reversed())
        return out

    def plan(self, lat, lon, dest, step_length=0.75):
        """Return route_details for the closest usable recorded route to dest, or None."""
        best = None
        for route in self.candidates_for(dest):
            details = build_route_details(route, lat, lon, dest, step_length=step_length)
            if details is None:
                continue
            key = (round(details["join_distance_m"] / 5.0), details["road_distance_m"])
            if best is None or key < best[0]:
                best = (key, details)
        return best[1] if best else None

    def all_landmark_names(self):
        names = []
        seen = set()
        for r in self.routes:
            for lm in r.landmarks:
                n = " ".join(str(lm.get("name") or "").split())
                if n and n.lower() not in seen:
                    seen.add(n.lower())
                    names.append(n)
        return names

    def landmarks_for(self, details):
        """Landmark dicts (name/lat/lon) of the route that produced details."""
        path = (details or {}).get("recorded_route_file")
        for r in self.routes:
            if r.path == path:
                return list(r.landmarks)
        return []


def load_landmark_names(routes_dir):
    """Landmark names from every recorded route in routes_dir (for the voice cache)."""
    try:
        return RecordedRouteStore(routes_dir, verbose=False).all_landmark_names()
    except Exception:
        return []
