//! Line of sight between enemies, from the map's walls and the smokes that are up.
//!
//! The rules are those of the training data: every player's eyes are 64 units above the feet, a
//! smoke blocks a ball of radius 144 for a fixed 22 s, and the "soon" signals assume that both
//! players keep their current velocity. Changing a rule here means retraining the model.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use awpy::geometry::VisibilityMesh;

use crate::features::{
    segment_intersects_sphere, vec3_norm, vec3_sub, EYE_HEIGHT_STAND, N_PLAYERS,
    SMOKE_CENTER_Z_OFFSET, SMOKE_RADIUS_HU,
};
use crate::gsi::GsiSnapshot;

const SMOKE_LIFETIME_S: f64 = 22.0;
const FUTURE_MAX_DIST_HU: f32 = 2500.0;

/// Walls only, walls and smokes, clear within 0.5 s, clear within 1 s.
/// Same order as EDGE_HAS_GEO_LOS to EDGE_HAS_FUTURE_LOS_10.
pub type Signals = [f32; 4];

struct Smoke {
    opened: f64,
    center: [f32; 3],
}

#[derive(Default)]
pub struct LineOfSight {
    /// Model file and map that `mesh` was loaded for; both empty when the model doesn't need it.
    loaded_for: (String, String),
    mesh: Option<VisibilityMesh>,
    warning: String,
    smokes: HashMap<String, Smoke>,
}

impl LineOfSight {
    /// Load the walls of `map` if the model needs them. Cheap to call on every step.
    /// Returns a line for the log when something changed.
    pub fn prepare(&mut self, needed: bool, model_path: &str, map: &str) -> Option<String> {
        let (model_path, map) = if needed && !map.is_empty() { (model_path, map) } else { ("", "") };
        if self.loaded_for.0 == model_path && self.loaded_for.1 == map {
            return None;
        }
        self.loaded_for = (model_path.to_string(), map.to_string());
        self.mesh = None;
        self.warning.clear();
        if map.is_empty() {
            return None;
        }
        match load_mesh(Path::new(model_path), map) {
            Ok(mesh) => {
                self.mesh = Some(mesh);
                Some(format!("Line of sight ready for {map}"))
            }
            Err(e) => {
                self.warning = format!("No line of sight on this map: {e}");
                Some(self.warning.clone())
            }
        }
    }

    pub fn is_ready(&self) -> bool {
        self.mesh.is_some()
    }

    pub fn warning(&self) -> &str {
        &self.warning
    }

    pub fn reset_round(&mut self) {
        self.smokes.clear();
    }

    /// Remember when each smoke opened, because the feed doesn't say when it stops blocking.
    pub fn track_smokes(&mut self, snap: &GsiSnapshot) {
        if snap.round_phase == "freezetime" {
            self.smokes.clear();
        }
        for (id, g) in snap.grenades.iter().filter(|(_, g)| g.gtype == "smoke") {
            if g.effecttime > 0.0 {
                let center = [g.position[0], g.position[1], g.position[2] + SMOKE_CENTER_Z_OFFSET];
                self.smokes
                    .entry(id.clone())
                    .or_insert(Smoke { opened: snap.timestamp, center })
                    .center = center;
            } else {
                self.smokes.remove(id);
            }
        }
    }

    /// Signals for every pair of living enemies. All zero while no map is loaded.
    pub fn signals(
        &self,
        now: f64,
        pos: &[[f32; 3]; N_PLAYERS],
        vel: &[[f32; 3]; N_PLAYERS],
        is_alive: &[bool; N_PLAYERS],
        side_t: &[bool; N_PLAYERS],
    ) -> [[Signals; N_PLAYERS]; N_PLAYERS] {
        let mut out = [[[0.0; 4]; N_PLAYERS]; N_PLAYERS];
        let Some(mesh) = &self.mesh else {
            return out;
        };
        let smokes: Vec<[f32; 3]> = self
            .smokes
            .values()
            .filter(|s| now - s.opened <= SMOKE_LIFETIME_S)
            .map(|s| s.center)
            .collect();
        // Eyes of player `i` after `s` seconds
        let eyes = |i: usize, s: f32| {
            let (p, v) = (pos[i], vel[i]);
            [p[0] + s * v[0], p[1] + s * v[1], p[2] + EYE_HEIGHT_STAND + s * v[2]]
        };
        let look = |i: usize, j: usize, s: f32| {
            let (a, b) = (eyes(i, s), eyes(j, s));
            let geo = mesh.is_visible(a, b);
            let clear = geo
                && !smokes
                    .iter()
                    .any(|&c| segment_intersects_sphere(a, b, c, SMOKE_RADIUS_HU));
            (geo, clear)
        };

        for i in 0..N_PLAYERS {
            for j in (i + 1)..N_PLAYERS {
                if !is_alive[i] || !is_alive[j] || side_t[i] == side_t[j] {
                    continue;
                }
                let (geo, clear) = look(i, j, 0.0);
                let near = vec3_norm(vec3_sub(pos[i], pos[j])) <= FUTURE_MAX_DIST_HU;
                let soon_05 = near && (clear || look(i, j, 0.5).1);
                let soon_10 = near && (soon_05 || look(i, j, 1.0).1);
                out[i][j] = [geo, clear, soon_05, soon_10].map(|on| if on { 1.0 } else { 0.0 });
                out[j][i] = out[i][j];
            }
        }
        out
    }
}

/// Find `maps/<map>.mesh` next to the model, next to the app, or in the working folder.
fn load_mesh(model_path: &Path, map: &str) -> Result<VisibilityMesh, String> {
    // Workshop maps are reported as "workshop/<id>/<name>"
    let name = map.rsplit(['/', '\\']).next().unwrap_or(map);
    let file = Path::new("maps").join(format!("{name}.mesh"));
    let mut folders: Vec<PathBuf> = Vec::new();
    folders.extend(model_path.parent().map(Path::to_path_buf));
    folders.extend(std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)));
    folders.push(PathBuf::from("."));
    let path = folders
        .iter()
        .map(|d| d.join(&file))
        .find(|p| p.is_file())
        .ok_or_else(|| format!("{} not found next to the model or the app", file.display()))?;
    VisibilityMesh::from_file(&path).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use awpy::geometry::Mesh;
    use serde_json::{json, Map, Value};

    use super::*;
    use crate::features::{OnlineFeatureTracker, EDGE_HAS_GEO_LOS, P_HAS_GEO_LOS};
    use crate::gsi::parse_gsi_payload;

    /// A wall at x = 0 that covers y < 0
    fn wall() -> LineOfSight {
        let mesh = Mesh {
            vertices: vec![[0.0, -5000.0, -500.0], [0.0, 0.0, -500.0], [0.0, 0.0, 500.0], [0.0, -5000.0, 500.0]],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        };
        LineOfSight { mesh: Some(VisibilityMesh::build(mesh)), ..Default::default() }
    }

    fn pair(sight: &LineOfSight, now: f64, y: f32, half_dist: f32, vy: f32) -> Signals {
        let (mut pos, mut vel) = ([[0.0; 3]; N_PLAYERS], [[0.0; 3]; N_PLAYERS]);
        let (mut alive, mut side_t) = ([false; N_PLAYERS], [false; N_PLAYERS]);
        pos[0] = [-half_dist, y, 0.0];
        pos[5] = [half_dist, y, 0.0];
        vel[0] = [0.0, vy, 0.0];
        vel[5] = [0.0, vy, 0.0];
        (alive[0], alive[5], side_t[5]) = (true, true, true);
        let out = sight.signals(now, &pos, &vel, &alive, &side_t);
        assert_eq!(out[0][5], out[5][0]);
        out[0][5]
    }

    fn smoke_snap(now: f64, effecttime: &str) -> GsiSnapshot {
        let payload = json!({
            "round": { "phase": "live" },
            "allgrenades": { "7": { "type": "smoke", "position": "0.0, 100.0, 0.0", "effecttime": effecttime } }
        });
        parse_gsi_payload(&payload, now)
    }

    #[test]
    fn walls_movement_and_distance() {
        let s = wall();
        assert_eq!(pair(&s, 0.0, 100.0, 500.0, 0.0), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(pair(&s, 0.0, -100.0, 500.0, 0.0), [0.0; 4]);
        assert_eq!(pair(&s, 0.0, -100.0, 500.0, 250.0), [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(pair(&s, 0.0, -200.0, 500.0, 250.0), [0.0, 0.0, 0.0, 1.0]);
        // The "soon" signals stop at 2,500 units
        assert_eq!(pair(&s, 0.0, 100.0, 1250.0, 0.0), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(pair(&s, 0.0, 100.0, 1251.0, 0.0), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(pair(&LineOfSight::default(), 0.0, 100.0, 500.0, 0.0), [0.0; 4]);
    }

    #[test]
    fn smoke_blocks_for_22_seconds() {
        let mut s = wall();
        s.track_smokes(&smoke_snap(9.0, "0.0"));
        assert_eq!(pair(&s, 9.0, 100.0, 500.0, 0.0)[1], 1.0);
        s.track_smokes(&smoke_snap(10.0, "0.2"));
        assert_eq!(pair(&s, 10.0, 100.0, 500.0, 0.0), [1.0, 0.0, 0.0, 0.0]);
        // Listed for longer, or gone early: the timer decides
        s.track_smokes(&smoke_snap(31.0, "21.0"));
        s.track_smokes(&GsiSnapshot { timestamp: 31.5, ..Default::default() });
        assert_eq!(pair(&s, 32.0, 100.0, 500.0, 0.0)[1], 0.0);
        assert_eq!(pair(&s, 32.1, 100.0, 500.0, 0.0)[1], 1.0);
        // Radius 144 around the smoke
        assert_eq!(pair(&s, 20.0, 243.0, 500.0, 0.0)[1], 0.0);
        assert_eq!(pair(&s, 20.0, 245.0, 500.0, 0.0)[1], 1.0);
        s.track_smokes(&GsiSnapshot { round_phase: "freezetime".into(), ..Default::default() });
        assert_eq!(pair(&s, 20.0, 100.0, 500.0, 0.0)[1], 1.0);
    }

    #[test]
    fn missing_map_file_warns_once() {
        let mut s = LineOfSight::default();
        assert!(s.prepare(false, "models/a.obsbin", "de_none").is_none() && s.warning().is_empty());
        assert!(s.prepare(true, "models/a.obsbin", "de_none").is_some() && !s.is_ready());
        assert!(s.prepare(true, "models/a.obsbin", "de_none").is_none() && !s.warning().is_empty());
        assert!(s.prepare(false, "models/a.obsbin", "de_none").is_none() && s.warning().is_empty());
    }

    /// Real rounds through the whole feature tracker, against the training code's answers.
    /// Set AUTO_OBSERVER_TEST_LOS_CASES to los_test_cases.json, with the `maps` folder beside it.
    #[test]
    fn matches_training_data() {
        let Ok(cases) = std::env::var("AUTO_OBSERVER_TEST_LOS_CASES") else {
            return;
        };
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&cases).unwrap()).unwrap();
        let (mut same, mut only_app, mut only_training) = ([0u32; 4], [0u32; 4], [0u32; 4]);
        let mut now = 0.0;
        for (n, round) in v["rounds"].as_array().unwrap().iter().enumerate() {
            let map = round["map"].as_str().unwrap();
            let mut tracker = OnlineFeatureTracker::new();
            tracker.sight.prepare(true, &cases, map);
            assert!(tracker.sight.is_ready(), "{}", tracker.sight.warning());
            let xyz = |v: &Value| format!("{}, {}, {}", v[0], v[1], v[2]);
            let start = now + 100.0;
            for step in round["steps"].as_array().unwrap() {
                let t = step["t"].as_f64().unwrap();
                now = start + t;
                let mut players = Map::new();
                for i in 0..N_PLAYERS {
                    let player = json!({
                        "team": if round["side_t"][i] == 1 { "T" } else { "CT" },
                        "observer_slot": (i + 1) % 10,
                        "position": xyz(&step["pos"][i]),
                        "forward": "1.0, 0.0, 0.0",
                        "state": { "health": if step["alive"][i] == 1 { 100 } else { 0 } }
                    });
                    players.insert(i.to_string(), player);
                }
                let mut grenades = Map::new();
                for (k, s) in round["smokes"].as_array().unwrap().iter().enumerate() {
                    let age = t - s["opens"].as_f64().unwrap();
                    if (0.0..23.0).contains(&age) {
                        let effecttime = format!("{:.2}", age + 0.01);
                        let g = json!({ "type": "smoke", "position": xyz(&s["pos"]), "effecttime": effecttime });
                        grenades.insert(k.to_string(), g);
                    }
                }
                let payload = json!({
                    "map": { "name": map, "phase": "live", "round": n },
                    "round": { "phase": "live" },
                    "allplayers": players,
                    "allgrenades": grenades
                });
                let snap = parse_gsi_payload(&payload, now);
                let f = tracker.step(&snap);
                let mut want = [[[0.0f32; 4]; N_PLAYERS]; N_PLAYERS];
                for p in step["los"].as_array().unwrap() {
                    let (i, j) = (p[0].as_u64().unwrap() as usize, p[1].as_u64().unwrap() as usize);
                    want[i][j] = std::array::from_fn(|k| p[2 + k].as_f64().unwrap() as f32);
                    want[j][i] = want[i][j];
                }
                for i in 0..N_PLAYERS {
                    for k in 0..4 {
                        let best = (0..N_PLAYERS).map(|j| f.x_edge[i][j][EDGE_HAS_GEO_LOS + k]).fold(0.0, f32::max);
                        assert_eq!(f.x_player[i][P_HAS_GEO_LOS + k], best);
                        for j in 0..N_PLAYERS {
                            match (f.x_edge[i][j][EDGE_HAS_GEO_LOS + k] > 0.5, want[i][j][k] > 0.5) {
                                (true, true) => same[k] += 1,
                                (true, false) => only_app[k] += 1,
                                (false, true) => only_training[k] += 1,
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        println!("same {same:?}, only in the app {only_app:?}, only in training {only_training:?}");
        for k in 0..4 {
            let n = same[k] as f64;
            assert!(n / (n + only_app[k] as f64) >= 0.99 && n / (n + only_training[k] as f64) >= 0.99);
        }
    }
}
