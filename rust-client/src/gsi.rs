//! CS2 Game State Integration (GSI) JSON payload parser.

use std::collections::HashMap;

use serde_json::Value;

pub fn weapon_to_category_index(weapon_name: &str) -> usize {
    if weapon_name.is_empty() {
        return 4;
    }
    let w: String = weapon_name
        .to_lowercase()
        .replace("weapon_", "")
        .chars()
        .filter(|c| *c != ' ' && *c != '-' && *c != '_')
        .collect();

    const SNIPERS: &[&str] = &["awp", "ssg08", "scar20", "g3sg1"];
    const RIFLES: &[&str] = &["ak47", "m4a1", "m4a4", "galil", "famas", "aug", "sg556", "sg553"];
    const SMG_HEAVY: &[&str] = &[
        "mp9", "mac10", "mp7", "mp5", "ump45", "p90", "bizon", "nova", "xm1014", "mag7",
        "sawedoff", "m249", "negev",
    ];
    const PISTOLS: &[&str] = &[
        "glock", "usp", "hkp2000", "p2000", "p250", "deagle", "fiveseven", "tec9", "cz75",
        "elite", "revolver",
    ];
    const GRENADES: &[&str] = &[
        "flash", "smoke", "hegrenade", "molotov", "incgrenade", "incendiary", "decoy",
    ];
    const C4: &[&str] = &["c4", "bomb"];

    if SNIPERS.iter().any(|k| w.contains(k)) {
        return 0;
    }
    if RIFLES.iter().any(|k| w.contains(k)) {
        return 1;
    }
    if SMG_HEAVY.iter().any(|k| w.contains(k)) {
        return 2;
    }
    if PISTOLS.iter().any(|k| w.contains(k)) {
        return 3;
    }
    if GRENADES.iter().any(|k| w.contains(k)) {
        return 5;
    }
    if C4.iter().any(|k| w.contains(k)) {
        return 6;
    }
    4
}

pub fn parse_vec3(raw: Option<&Value>) -> [f32; 3] {
    let Some(v) = raw else {
        return [0.0; 3];
    };
    if let Some(s) = v.as_str() {
        let mut it = s.replace(',', " ").split_whitespace().filter_map(|p| p.parse::<f32>().ok()).collect::<Vec<_>>();
        if it.len() >= 3 {
            return [it.remove(0), it.remove(0), it.remove(0)];
        }
    } else if let Some(arr) = v.as_array() {
        if arr.len() >= 3 {
            return [
                arr[0].as_f64().unwrap_or(0.0) as f32,
                arr[1].as_f64().unwrap_or(0.0) as f32,
                arr[2].as_f64().unwrap_or(0.0) as f32,
            ];
        }
    }
    [0.0; 3]
}

pub fn forward_vec_to_yaw_pitch(fwd: [f32; 3]) -> (f32, f32) {
    let (fx, fy, fz) = (fwd[0] as f64, fwd[1] as f64, fwd[2] as f64);
    let norm = (fx * fx + fy * fy + fz * fz).sqrt();
    if norm < 1e-6 {
        return (0.0, 0.0);
    }
    let yaw = (fy / norm).atan2(fx / norm).to_degrees() as f32;
    let pitch = (-fz / norm).clamp(-1.0, 1.0).asin().to_degrees() as f32;
    (yaw, pitch)
}

fn val_f32(v: Option<&Value>, default: f32) -> f32 {
    let Some(v) = v else {
        return default;
    };
    if let Some(f) = v.as_f64() {
        return f as f32;
    }
    if let Some(s) = v.as_str() {
        return s.parse::<f32>().unwrap_or(default);
    }
    default
}

fn val_i32(v: Option<&Value>, default: i32) -> i32 {
    let Some(v) = v else {
        return default;
    };
    if let Some(i) = v.as_i64() {
        return i as i32;
    }
    if let Some(f) = v.as_f64() {
        return f as i32;
    }
    if let Some(s) = v.as_str() {
        return s.parse::<f32>().map(|f| f as i32).unwrap_or(default);
    }
    default
}

#[derive(Debug, Clone)]
pub struct GsiPlayer {
    pub steamid: String,
    pub name: String,
    pub team: String,
    pub observer_slot: i32,
    pub position: [f32; 3],
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub health: f32,
    pub armor: f32,
    pub helmet: bool,
    pub defusekit: bool,
    pub flashed: f32,
    pub equip_value: f32,
    pub round_kills: i32,
    pub round_totaldmg: f32,
    pub match_kills: i32,
    pub match_deaths: i32,
    pub active_weapon: String,
    pub active_weapon_cat: usize,
    pub active_ammo_clip: Option<i32>,
    pub is_reloading: bool,
    pub has_bomb: bool,
    pub has_flash: bool,
    pub has_smoke: bool,
    pub has_he_or_molly: bool,
    pub grenade_count: i32,
}

impl GsiPlayer {
    pub fn is_alive(&self) -> bool {
        self.health > 0.0
    }
    pub fn side_is_t(&self) -> bool {
        self.team.eq_ignore_ascii_case("T")
    }
}

#[derive(Debug, Clone, Default)]
pub struct GsiBomb {
    pub state: String,
    pub position: Option<[f32; 3]>,
    pub countdown: Option<f32>,
    pub player_steamid: String,
}

#[derive(Debug, Clone)]
pub struct GsiGrenade {
    pub entity_id: String,
    pub owner: String,
    pub gtype: String,
    pub position: [f32; 3],
    pub effecttime: f32,
}

#[derive(Debug, Clone, Default)]
pub struct GsiSnapshot {
    pub timestamp: f64,
    pub map_name: String,
    pub map_phase: String,
    pub round_num: i32,
    pub round_phase: String,
    pub phase_name: String,
    pub phase_ends_in: Option<f32>,
    pub score_ct: i32,
    pub score_t: i32,
    pub observed_steamid: String,
    pub is_spectator: bool,
    pub players: HashMap<String, GsiPlayer>,
    pub bomb: GsiBomb,
    pub grenades: HashMap<String, GsiGrenade>,
}

fn parse_player(steamid: &str, p: &Value) -> GsiPlayer {
    let state = p.get("state");
    let mstats = p.get("match_stats");
    let pos = parse_vec3(p.get("position"));
    let fwd = parse_vec3(p.get("forward"));
    let (yaw_deg, pitch_deg) = forward_vec_to_yaw_pitch(fwd);

    let mut obs_slot = val_i32(p.get("observer_slot"), -1);
    if obs_slot == 10 {
        obs_slot = 0;
    }

    let mut active_weapon = String::new();
    let mut active_weapon_cat = 4usize;
    let mut active_ammo_clip: Option<i32> = None;
    let mut is_reloading = false;
    let mut has_bomb = false;
    let mut has_flash = false;
    let mut has_smoke = false;
    let mut has_he_or_molly = false;
    let mut grenade_count = 0i32;

    if let Some(weps) = p.get("weapons").and_then(|v| v.as_object()) {
        for w in weps.values() {
            let wname = w.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let wlow = wname.to_lowercase();
            let wtype = w.get("type").and_then(|v| v.as_str()).unwrap_or("").to_lowercase();
            let wstate = w.get("state").and_then(|v| v.as_str()).unwrap_or("").to_lowercase();

            if wlow.contains("c4") || wtype == "c4" {
                has_bomb = true;
            }
            if wlow.contains("flash") {
                has_flash = true;
                grenade_count += 1;
            } else if wlow.contains("smoke") {
                has_smoke = true;
                grenade_count += 1;
            } else if wlow.contains("hegrenade") || wlow.contains("molotov") || wlow.contains("incgrenade") || wlow.contains("incendiary") {
                has_he_or_molly = true;
                grenade_count += 1;
            } else if wlow.contains("decoy") || wtype == "grenade" {
                grenade_count += 1;
            }

            if wstate == "active" || wstate == "reloading" {
                active_weapon = wname.to_string();
                active_weapon_cat = weapon_to_category_index(wname);
                is_reloading = wstate == "reloading";
                active_ammo_clip = w.get("ammo_clip").map(|v| val_i32(Some(v), 0));
            }
        }
    }

    GsiPlayer {
        steamid: steamid.to_string(),
        name: p
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("Player")
            .to_string(),
        team: p
            .get("team")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_uppercase(),
        observer_slot: obs_slot,
        position: pos,
        yaw_deg,
        pitch_deg,
        health: val_f32(state.and_then(|s| s.get("health")), 0.0),
        armor: val_f32(state.and_then(|s| s.get("armor")), 0.0),
        helmet: state.and_then(|s| s.get("helmet")).and_then(|v| v.as_bool()).unwrap_or(false),
        defusekit: state.and_then(|s| s.get("defusekit")).and_then(|v| v.as_bool()).unwrap_or(false),
        flashed: val_f32(state.and_then(|s| s.get("flashed")), 0.0),
        equip_value: val_f32(state.and_then(|s| s.get("equip_value")), 0.0),
        round_kills: val_i32(state.and_then(|s| s.get("round_kills")), 0),
        round_totaldmg: val_f32(state.and_then(|s| s.get("round_totaldmg")), 0.0),
        match_kills: val_i32(mstats.and_then(|s| s.get("kills")), 0),
        match_deaths: val_i32(mstats.and_then(|s| s.get("deaths")), 0),
        active_weapon,
        active_weapon_cat,
        active_ammo_clip,
        is_reloading,
        has_bomb,
        has_flash,
        has_smoke,
        has_he_or_molly,
        grenade_count,
    }
}

pub fn parse_gsi_payload(payload: &Value, timestamp: f64) -> GsiSnapshot {
    let map_obj = payload.get("map");
    let round_obj = payload.get("round");
    let phase_obj = payload.get("phase_countdowns");
    let player_obj = payload.get("player");

    let mut players = HashMap::new();
    let mut is_spectator = false;
    if let Some(ap) = payload.get("allplayers").and_then(|v| v.as_object()) {
        if !ap.is_empty() {
            is_spectator = true;
            for (sid, pdata) in ap {
                let team = pdata.get("team").and_then(|v| v.as_str()).unwrap_or("");
                if team.eq_ignore_ascii_case("T") || team.eq_ignore_ascii_case("CT") {
                    players.insert(sid.clone(), parse_player(sid, pdata));
                }
            }
        }
    }

    let bomb = if let Some(b) = payload.get("bomb").and_then(|v| v.as_object()) {
        GsiBomb {
            state: b.get("state").and_then(|v| v.as_str()).unwrap_or("").to_lowercase(),
            position: b.get("position").map(|v| parse_vec3(Some(v))),
            countdown: b.get("countdown").map(|v| val_f32(Some(v), 0.0)),
            player_steamid: b.get("player").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        }
    } else {
        GsiBomb {
            state: round_obj
                .and_then(|r| r.get("bomb"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_lowercase(),
            ..Default::default()
        }
    };

    let mut grenades = HashMap::new();
    if let Some(ag) = payload.get("allgrenades").and_then(|v| v.as_object()) {
        for (eid, gdata) in ag {
            grenades.insert(
                eid.clone(),
                GsiGrenade {
                    entity_id: eid.clone(),
                    owner: gdata.get("owner").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    gtype: gdata.get("type").and_then(|v| v.as_str()).unwrap_or("").to_lowercase(),
                    position: parse_vec3(gdata.get("position")),
                    effecttime: val_f32(gdata.get("effecttime"), 0.0),
                },
            );
        }
    }

    GsiSnapshot {
        timestamp,
        map_name: map_obj.and_then(|m| m.get("name")).and_then(|v| v.as_str()).unwrap_or("").to_string(),
        map_phase: map_obj.and_then(|m| m.get("phase")).and_then(|v| v.as_str()).unwrap_or("").to_lowercase(),
        round_num: val_i32(map_obj.and_then(|m| m.get("round")), 0) + 1,
        round_phase: round_obj.and_then(|r| r.get("phase")).and_then(|v| v.as_str()).unwrap_or("").to_lowercase(),
        phase_name: phase_obj.and_then(|p| p.get("phase")).and_then(|v| v.as_str()).unwrap_or("").to_lowercase(),
        phase_ends_in: phase_obj.and_then(|p| p.get("phase_ends_in")).map(|v| val_f32(Some(v), 0.0)),
        score_ct: val_i32(map_obj.and_then(|m| m.get("team_ct")).and_then(|t| t.get("score")), 0),
        score_t: val_i32(map_obj.and_then(|m| m.get("team_t")).and_then(|t| t.get("score")), 0),
        observed_steamid: player_obj
            .and_then(|p| p.get("steamid"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        is_spectator,
        players,
        bomb,
        grenades,
    }
}
