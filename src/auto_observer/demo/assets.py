"""Safe awpy 3.x map asset loader (NavMesh + VisibilityChecker + area-pair path cache).

Isolates `AWPY_DATA_DIR` away from legacy `~/.awpy/maps` directories that break
`awpy.data.resolve_version()`, and caches pairwise NavMesh distances by area ID so
per-tick spatial queries run in O(1) time.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import awpy.data
from awpy import NavMesh, VisibilityChecker

DEFAULT_CACHE_REL = Path("data") / "awpy_cache"


def get_awpy_data_dir(cache_dir: Path | None = None) -> Path:
    """Return an isolated awpy 3.x cache directory and configure awpy.data to use it."""
    if cache_dir is None:
        env = os.environ.get("AUTO_OBSERVER_AWPY_DIR")
        if env:
            cache_dir = Path(env).expanduser()
        else:
            cache_dir = Path.cwd() / DEFAULT_CACHE_REL
    cache_dir = cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    awpy.data.AWPY_DATA_DIR = cache_dir
    return cache_dir


def resolve_numeric_version(cache_dir: Path | None = None, version: int | None = None) -> str:
    """Resolve a numeric awpy-data ClientVersion tag, ignoring non-numeric legacy folders."""
    root = get_awpy_data_dir(cache_dir)
    if version is not None:
        return str(version)
    numeric = sorted(
        [p.name for p in root.iterdir() if p.is_dir() and p.name.isdigit()],
        key=int,
    )
    if numeric:
        return numeric[-1]
    return awpy.data.latest_version()


@dataclass
class MapAssets:
    """Loaded map geometry & navigation mesh with fast area-pair distance caching."""

    map_name: str
    nav: NavMesh | None = None
    vis: VisibilityChecker | None = None
    radar_path: Path | None = None
    map_meta: dict | None = None
    _area_centroids: dict[int, tuple[float, float, float]] = field(default_factory=dict, repr=False)
    _area_dist_cache: dict[tuple[int, int], float] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.nav is not None and not self._area_centroids:
            try:
                areas_df = self.nav.areas
                for row in areas_df.select(
                    "area_id", "centroid_x", "centroid_y", "centroid_z"
                ).iter_rows():
                    self._area_centroids[int(row[0])] = (
                        float(row[1]),
                        float(row[2]),
                        float(row[3]),
                    )
            except Exception:
                self._area_centroids = {}

    def find_area_id(self, point: tuple[float, float, float]) -> int | None:
        if self.nav is None:
            return None
        try:
            area_id = self.nav.find_area(point)
        except Exception:
            return None
        return int(area_id) if area_id is not None else None

    def nav_distance(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        area_a: int | None = None,
        area_b: int | None = None,
        fallback_3d: float | None = None,
    ) -> float:
        """Compute cached NavMesh shortest-path distance between 3D points a and b."""
        if self.nav is None:
            if fallback_3d is not None:
                return fallback_3d
            return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5)

        if area_a is None:
            area_a = self.find_area_id(a)
        if area_b is None:
            area_b = self.find_area_id(b)

        if area_a is None or area_b is None:
            if fallback_3d is not None:
                return fallback_3d
            return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5)

        if area_a == area_b:
            if fallback_3d is not None:
                return fallback_3d
            return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5)

        key = (area_a, area_b) if area_a < area_b else (area_b, area_a)
        cached = self._area_dist_cache.get(key)
        if cached is not None:
            return cached

        dist: float | None = None
        try:
            path_ids = self.nav.find_path(area_a, area_b, weight="distance")
            if path_ids and len(path_ids) >= 2 and self._area_centroids:
                total = 0.0
                prev_c = self._area_centroids.get(int(path_ids[0]))
                for aid in path_ids[1:]:
                    cur_c = self._area_centroids.get(int(aid))
                    if prev_c is not None and cur_c is not None:
                        total += (
                            (cur_c[0] - prev_c[0]) ** 2
                            + (cur_c[1] - prev_c[1]) ** 2
                            + (cur_c[2] - prev_c[2]) ** 2
                        ) ** 0.5
                    prev_c = cur_c
                dist = total
        except Exception:
            dist = None

        if dist is None or dist <= 0.0:
            if fallback_3d is not None:
                dist = fallback_3d
            else:
                dist = float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5)

        self._area_dist_cache[key] = dist
        return dist

    def is_visible(self, a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
        if self.vis is None:
            return False
        try:
            return bool(self.vis.is_visible(a, b))
        except Exception:
            return False


_ASSETS_CACHE: dict[tuple[str, str], MapAssets] = {}


def load_map_assets(
    map_name: str,
    *,
    cache_dir: Path | None = None,
    version: int | None = None,
    allow_download: bool = True,
) -> MapAssets:
    """Load and memoize NavMesh, VisibilityChecker, and radar metadata for a CS2 map."""
    root = get_awpy_data_dir(cache_dir)
    cache_key = (str(root), map_name)
    if cache_key in _ASSETS_CACHE:
        return _ASSETS_CACHE[cache_key]

    nav: NavMesh | None = None
    vis: VisibilityChecker | None = None
    radar_path: Path | None = None
    map_meta: dict | None = None

    try:
        tag = resolve_numeric_version(root, version)
        tag_int = int(tag) if tag.isdigit() else None
        if allow_download or (root / tag / "navs" / f"{map_name}.nav").exists():
            nav = NavMesh(map_name, version=tag_int)
        if allow_download or (root / tag / "geometry" / f"{map_name}.mesh").exists():
            vis = VisibilityChecker(map_name, version=tag_int)
        try:
            radar_path = awpy.data.radar_path(map_name, version=tag_int)
        except Exception:
            radar_path = None
        try:
            all_meta = awpy.data.map_data(version=tag_int)
            map_meta = all_meta.get(map_name)
        except Exception:
            map_meta = None
    except Exception:
        # Graceful fallback if offline or map not present in awpy-data release.
        nav = None
        vis = None

    assets = MapAssets(
        map_name=map_name,
        nav=nav,
        vis=vis,
        radar_path=radar_path,
        map_meta=map_meta,
    )
    _ASSETS_CACHE[cache_key] = assets
    return assets
