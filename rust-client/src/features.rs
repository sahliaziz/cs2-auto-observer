//! Real-time causal 4 Hz feature extractor matching `auto_observer/features/schema.py`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::f32::consts::PI;

use crate::gsi::{GsiPlayer, GsiSnapshot};
use crate::los::LineOfSight;

pub const N_PLAYERS: usize = 10;
pub const PLAYER_DIM: usize = 63;
pub const EDGE_DIM: usize = 13;
pub const GLOBAL_DIM: usize = 17;
pub const OBS_DIM: usize = 9;

// Canonical player feature indices (0..62)
pub const P_IS_ALIVE: usize = 0;
pub const P_HEALTH_NORM: usize = 1;
pub const P_ARMOR_NORM: usize = 2;
pub const P_HAS_HELMET: usize = 3;
pub const P_HAS_DEFUSER: usize = 4;
pub const P_HAS_BOMB: usize = 5;
pub const P_SIDE_IS_T: usize = 6;
pub const P_IS_CLUTCHER: usize = 7;
pub const P_IS_PLANTING: usize = 8;
pub const P_IS_DEFUSING: usize = 9;
pub const P_IS_IN_BOMB_ZONE: usize = 10;
pub const P_SPEED_NORM: usize = 11;
pub const P_SPEED_XY_NORM: usize = 12;
pub const P_VEL_Z_NORM: usize = 13;
pub const P_IS_CROUCHED: usize = 14;
pub const P_IS_WALKING: usize = 15;
pub const P_IS_JUMPING: usize = 16;
pub const P_YAW_ANGULAR_SPEED: usize = 17;
pub const P_WEP_SNIPER: usize = 18; // +0..6
pub const P_IS_SCOPED: usize = 25;
pub const P_IS_RELOADING: usize = 26;
pub const P_EQUIP_VALUE_NORM: usize = 27;
pub const P_HAS_FLASH: usize = 28;
pub const P_HAS_SMOKE: usize = 29;
pub const P_HAS_HE_OR_MOLLY: usize = 30;
pub const P_LOG_TIME_SINCE_SHOT: usize = 31;
pub const P_SHOTS_05S: usize = 32;
pub const P_SHOTS_20S: usize = 33;
pub const P_LOG_TIME_SINCE_DMG_DEALT: usize = 34;
pub const P_DMG_DEALT_20S: usize = 35;
pub const P_LOG_TIME_SINCE_DMG_TAKEN: usize = 36;
pub const P_DMG_TAKEN_20S: usize = 37;
pub const P_LOG_TIME_SINCE_KILL: usize = 38;
pub const P_KILLS_IN_ROUND: usize = 39;
pub const P_IS_MULTIKILL_STREAK: usize = 40;
pub const P_IS_BLINDED: usize = 41;
pub const P_FLASH_DURATION: usize = 42;
pub const P_THREW_UTIL_15S: usize = 43;
pub const P_FLASHED_ENEMY_20S: usize = 44;
pub const P_LOG_MIN_ENEMY_DIST_3D: usize = 45;
pub const P_LOG_SECOND_ENEMY_DIST_3D: usize = 46;
pub const P_LOG_MIN_ENEMY_NAV_DIST: usize = 47;
pub const P_ENEMIES_WITHIN_800: usize = 48;
pub const P_ENEMIES_WITHIN_1600: usize = 49;
pub const P_TEAMMATES_WITHIN_600: usize = 50;
pub const P_HAS_GEO_LOS: usize = 51;
pub const P_HAS_CLEAR_LOS: usize = 52;
pub const P_HAS_FUTURE_LOS_05: usize = 53;
pub const P_HAS_FUTURE_LOS_10: usize = 54;
pub const P_MIN_AIM_ANGLE_TO_ENEMY: usize = 55;
pub const P_MIN_ENEMY_AIM_ANGLE_TO_ME: usize = 56;
pub const P_MAX_CLOSING_SPEED: usize = 57;
pub const P_LOG_DIST_TO_BOMB_3D: usize = 58;
pub const P_LOG_DIST_TO_BOMB_NAV: usize = 59;
pub const P_MATCH_KILLS_NORM: usize = 60;
pub const P_MATCH_KD_SMOOTH: usize = 61;
pub const P_MATCH_ADR_NORM: usize = 62;

// Canonical edge feature indices (0..12)
pub const EDGE_IS_SAME_TEAM: usize = 0;
pub const EDGE_BOTH_ALIVE: usize = 1;
pub const EDGE_LOG_DIST_3D: usize = 2;
pub const EDGE_LOG_NAV_DIST: usize = 3;
pub const EDGE_HAS_GEO_LOS: usize = 4;
pub const EDGE_HAS_CLEAR_LOS: usize = 5;
pub const EDGE_HAS_FUTURE_LOS_05: usize = 6;
pub const EDGE_HAS_FUTURE_LOS_10: usize = 7;
pub const EDGE_AIM_ANGLE_I_TO_J_NORM: usize = 8;
pub const EDGE_AIM_ANGLE_J_TO_I_NORM: usize = 9;
pub const EDGE_CLOSING_SPEED_NORM: usize = 10;
pub const EDGE_RECENT_DMG_I_TO_J_3S: usize = 11;
pub const EDGE_I_KILLED_J_3S: usize = 12;

// Canonical global feature indices (0..16)
const G_TIME_SINCE_FREEZE_END: usize = 0;
const G_ROUND_TIME_REMAINING: usize = 1;
const G_IS_BOMB_PLANTED: usize = 2;
const G_TIME_SINCE_PLANT: usize = 3;
const G_BOMB_TIME_REMAINING: usize = 4;
const G_ANYONE_PLANTING: usize = 7;
const G_ANYONE_DEFUSING: usize = 8;
const G_ALIVE_T_NORM: usize = 9;
const G_ALIVE_CT_NORM: usize = 10;
const G_ALIVE_DIFF_NORM: usize = 11;
const G_IS_CLUTCH_ROUND: usize = 12;
const G_ROUND_NUM_NORM: usize = 13;
const G_SCORE_DIFF_NORM: usize = 14;
const G_IS_PISTOL_ROUND: usize = 15;
const G_T_EQUIP_RATIO: usize = 16;

const MAX_EVENT_AGE_S: f64 = 30.0;
const DEFAULT_DIST_HU: f32 = 4000.0;
const ROUND_TIME_S: f32 = 115.0;
const C4_TIMER_S: f32 = 40.0;
pub(crate) const EYE_HEIGHT_STAND: f32 = 64.0;
const TARGET_CHEST_HEIGHT: f32 = 46.0;
pub(crate) const SMOKE_RADIUS_HU: f32 = 144.0;
pub(crate) const SMOKE_CENTER_Z_OFFSET: f32 = 60.0;

#[derive(Debug, Clone)]
pub struct OnlineStepFeatures {
    pub dt_step: f32,
    pub round_num: i32,
    pub round_phase: String,
    pub new_round: bool,
    pub slot_steamids: [String; N_PLAYERS],
    pub slot_names: [String; N_PLAYERS],
    pub slot_teams: [String; N_PLAYERS],
    pub slot_observer_keys: [i32; N_PLAYERS],
    pub slot_weapons: [String; N_PLAYERS],
    pub slot_health: [f32; N_PLAYERS],
    pub observed_idx: i32,
    pub x_player: [[f32; PLAYER_DIM]; N_PLAYERS],
    pub x_edge: [[[f32; EDGE_DIM]; N_PLAYERS]; N_PLAYERS],
    pub x_global: [f32; GLOBAL_DIM],
    pub is_alive: [bool; N_PLAYERS],
    pub time_since_death: [f32; N_PLAYERS],
    pub has_line_of_sight: bool,
}

fn angle_delta_deg(cur: f32, prev: f32) -> f32 {
    let mut d = (cur - prev + 180.0) % 360.0;
    if d < 0.0 {
        d += 360.0;
    }
    (d - 180.0).abs()
}

fn view_dir_unit(yaw_deg: f32, pitch_deg: f32) -> [f32; 3] {
    let y = (yaw_deg as f64).to_radians();
    let p = (pitch_deg as f64).to_radians();
    let cp = p.cos();
    [(cp * y.cos()) as f32, (cp * y.sin()) as f32, (-p.sin()) as f32]
}

pub(crate) fn vec3_norm(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

pub(crate) fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn segment_intersects_sphere(p0: [f32; 3], p1: [f32; 3], center: [f32; 3], radius: f32) -> bool {
    let d = vec3_sub(p1, p0);
    let len_sq = vec3_dot(d, d);
    if len_sq < 1e-8 {
        let diff = vec3_sub(p0, center);
        return vec3_dot(diff, diff) <= radius * radius;
    }
    let t = (vec3_dot(vec3_sub(center, p0), d) / len_sq).clamp(0.0, 1.0);
    let closest = [p0[0] + t * d[0], p0[1] + t * d[1], p0[2] + t * d[2]];
    let diff = vec3_sub(closest, center);
    vec3_dot(diff, diff) <= radius * radius
}

fn prune_ts(dq: &mut VecDeque<f64>, now: f64, max_age: f64) {
    let cutoff = now - max_age;
    while dq.front().map(|&t| t < cutoff).unwrap_or(false) {
        dq.pop_front();
    }
}

fn prune_tv(dq: &mut VecDeque<(f64, f32)>, now: f64, max_age: f64) {
    let cutoff = now - max_age;
    while dq.front().map(|&(t, _)| t < cutoff).unwrap_or(false) {
        dq.pop_front();
    }
}

fn last_age_ts(dq: &VecDeque<f64>, now: f64) -> f32 {
    dq.back()
        .map(|&t| (now - t).clamp(0.0, MAX_EVENT_AGE_S) as f32)
        .unwrap_or(MAX_EVENT_AGE_S as f32)
}

fn last_age_tv(dq: &VecDeque<(f64, f32)>, now: f64) -> f32 {
    dq.back()
        .map(|&(t, _)| (now - t).clamp(0.0, MAX_EVENT_AGE_S) as f32)
        .unwrap_or(MAX_EVENT_AGE_S as f32)
}

fn count_window(dq: &VecDeque<f64>, now: f64, win_s: f64) -> usize {
    let cutoff = now - win_s;
    dq.iter().rev().take_while(|&&t| t >= cutoff).count()
}

fn sum_window(dq: &VecDeque<(f64, f32)>, now: f64, win_s: f64) -> f32 {
    let cutoff = now - win_s;
    dq.iter().rev().take_while(|&&(t, _)| t >= cutoff).map(|&(_, v)| v).sum()
}

pub struct OnlineFeatureTracker {
    pub sight: LineOfSight,
    sid_to_slot: HashMap<String, usize>,
    slot_to_sid: [String; N_PLAYERS],
    slot_teams: [String; N_PLAYERS],
    slot_names: [String; N_PLAYERS],

    cur_map: String,
    cur_round_num: i32,
    cur_round_phase: String,
    round_live_start_ts: f64,
    bomb_plant_ts: Option<f64>,
    last_bomb_xyz: Option<[f32; 3]>,
    last_ts: Option<f64>,

    prev_pos: [[f32; 3]; N_PLAYERS],
    prev_yaw: [f32; N_PLAYERS],
    prev_alive: [bool; N_PLAYERS],
    prev_hp: [f32; N_PLAYERS],
    prev_ammo: [Option<i32>; N_PLAYERS],
    prev_weapon: [String; N_PLAYERS],
    prev_round_kills: [i32; N_PLAYERS],
    prev_round_dmg: [f32; N_PLAYERS],
    prev_grenade_count: [i32; N_PLAYERS],
    death_ts: [f64; N_PLAYERS],
    cum_match_dmg: [f64; N_PLAYERS],
    seen_grenade_ids: HashSet<String>,

    shots: [VecDeque<f64>; N_PLAYERS],
    dmg_dealt: [VecDeque<(f64, f32)>; N_PLAYERS],
    dmg_taken: [VecDeque<(f64, f32)>; N_PLAYERS],
    kills: [VecDeque<f64>; N_PLAYERS],
    util_throws: [VecDeque<f64>; N_PLAYERS],
    pair_dmg: Vec<Vec<VecDeque<(f64, f32)>>>,
    pair_kills: Vec<Vec<VecDeque<f64>>>,
}

impl OnlineFeatureTracker {
    pub fn new() -> Self {
        Self {
            sight: LineOfSight::default(),
            sid_to_slot: HashMap::new(),
            slot_to_sid: std::array::from_fn(|_| String::new()),
            slot_teams: std::array::from_fn(|_| String::new()),
            slot_names: std::array::from_fn(|_| String::new()),
            cur_map: String::new(),
            cur_round_num: -1,
            cur_round_phase: String::new(),
            round_live_start_ts: 0.0,
            bomb_plant_ts: None,
            last_bomb_xyz: None,
            last_ts: None,
            prev_pos: [[0.0; 3]; N_PLAYERS],
            prev_yaw: [0.0; N_PLAYERS],
            prev_alive: [false; N_PLAYERS],
            prev_hp: [0.0; N_PLAYERS],
            prev_ammo: [None; N_PLAYERS],
            prev_weapon: std::array::from_fn(|_| String::new()),
            prev_round_kills: [0; N_PLAYERS],
            prev_round_dmg: [0.0; N_PLAYERS],
            prev_grenade_count: [0; N_PLAYERS],
            death_ts: [-1.0; N_PLAYERS],
            cum_match_dmg: [0.0; N_PLAYERS],
            seen_grenade_ids: HashSet::new(),
            shots: std::array::from_fn(|_| VecDeque::new()),
            dmg_dealt: std::array::from_fn(|_| VecDeque::new()),
            dmg_taken: std::array::from_fn(|_| VecDeque::new()),
            kills: std::array::from_fn(|_| VecDeque::new()),
            util_throws: std::array::from_fn(|_| VecDeque::new()),
            pair_dmg: (0..N_PLAYERS).map(|_| (0..N_PLAYERS).map(|_| VecDeque::new()).collect()).collect(),
            pair_kills: (0..N_PLAYERS).map(|_| (0..N_PLAYERS).map(|_| VecDeque::new()).collect()).collect(),
        }
    }

    pub fn reset_match(&mut self) {
        self.sid_to_slot.clear();
        for i in 0..N_PLAYERS {
            self.slot_to_sid[i].clear();
            self.slot_teams[i].clear();
            self.slot_names[i].clear();
            self.cum_match_dmg[i] = 0.0;
        }
        self.cur_round_num = -1;
        self.cur_round_phase.clear();
        self.reset_round(0.0);
    }

    pub fn reset_round(&mut self, now: f64) {
        self.round_live_start_ts = now;
        self.bomb_plant_ts = None;
        self.last_bomb_xyz = None;
        self.last_ts = None;
        self.prev_alive = [false; N_PLAYERS];
        self.prev_hp = [0.0; N_PLAYERS];
        self.prev_ammo = [None; N_PLAYERS];
        self.prev_round_kills = [0; N_PLAYERS];
        self.prev_round_dmg = [0.0; N_PLAYERS];
        self.prev_grenade_count = [0; N_PLAYERS];
        self.death_ts = [-1.0; N_PLAYERS];
        self.seen_grenade_ids.clear();
        self.sight.reset_round();
        for i in 0..N_PLAYERS {
            self.prev_weapon[i].clear();
            self.shots[i].clear();
            self.dmg_dealt[i].clear();
            self.dmg_taken[i].clear();
            self.kills[i].clear();
            self.util_throws[i].clear();
            for j in 0..N_PLAYERS {
                self.pair_dmg[i][j].clear();
                self.pair_kills[i][j].clear();
            }
        }
    }

    fn update_roster(&mut self, players: &HashMap<String, GsiPlayer>) {
        let mut items: Vec<(&String, &GsiPlayer)> = players.iter().collect();
        items.sort_by_key(|(sid, p)| {
            let order = if p.observer_slot == 0 {
                10
            } else if p.observer_slot > 0 {
                p.observer_slot
            } else {
                99
            };
            (order, (*sid).clone())
        });

        for (sid, p) in items {
            let idx = if let Some(&existing) = self.sid_to_slot.get(sid) {
                existing
            } else {
                let mut free = None;
                for i in 0..N_PLAYERS {
                    if self.slot_to_sid[i].is_empty() {
                        free = Some(i);
                        break;
                    }
                }
                if free.is_none() {
                    for i in 0..N_PLAYERS {
                        if !players.contains_key(&self.slot_to_sid[i]) {
                            let old = self.slot_to_sid[i].clone();
                            self.sid_to_slot.remove(&old);
                            free = Some(i);
                            break;
                        }
                    }
                }
                let Some(slot_i) = free else {
                    continue;
                };
                self.sid_to_slot.insert(sid.clone(), slot_i);
                self.slot_to_sid[slot_i] = sid.clone();
                slot_i
            };
            self.slot_names[idx] = p.name.clone();
            if !p.team.is_empty() {
                self.slot_teams[idx] = p.team.clone();
            }
        }
    }

    pub fn step(&mut self, snap: &GsiSnapshot) -> OnlineStepFeatures {
        let now = snap.timestamp;
        let map_name = snap.map_name.to_lowercase();
        let mut new_round = false;

        if !map_name.is_empty() && map_name != self.cur_map {
            self.cur_map = map_name.clone();
            self.reset_match();
            new_round = true;
        }
        if snap.round_num != self.cur_round_num {
            self.cur_round_num = snap.round_num;
            self.reset_round(now);
            new_round = true;
        } else if snap.round_phase == "live" && self.cur_round_phase == "freezetime" {
            self.round_live_start_ts = now;
            self.bomb_plant_ts = None;
            new_round = true;
        }
        self.cur_round_phase = snap.round_phase.clone();

        self.update_roster(&snap.players);

        let dt_step = self
            .last_ts
            .map(|lt| ((now - lt) as f32).clamp(0.05, 1.0))
            .unwrap_or(0.25);
        self.last_ts = Some(now);

        let mut pos = [[0.0f32; 3]; N_PLAYERS];
        let mut vel = [[0.0f32; 3]; N_PLAYERS];
        let mut yaw = [0.0f32; N_PLAYERS];
        let mut pitch = [0.0f32; N_PLAYERS];
        let mut is_alive = [false; N_PLAYERS];
        let mut side_t = [false; N_PLAYERS];
        let mut slot_obs_keys = [-1i32; N_PLAYERS];
        let mut slot_weapons: [String; N_PLAYERS] = std::array::from_fn(|_| String::new());
        let mut slot_health = [0.0f32; N_PLAYERS];

        let mut attackers_dmg: Vec<usize> = Vec::new();
        let mut victims_dmg: Vec<(usize, f32)> = Vec::new();
        let mut killers: Vec<usize> = Vec::new();
        let mut victims_kill: Vec<usize> = Vec::new();

        for i in 0..N_PLAYERS {
            let sid = &self.slot_to_sid[i];
            side_t[i] = self.slot_teams[i] == "T";
            let p_opt = if sid.is_empty() { None } else { snap.players.get(sid) };
            if let Some(p) = p_opt {
                slot_obs_keys[i] = p.observer_slot;
                slot_weapons[i] = p.active_weapon.replace("weapon_", "");
                slot_health[i] = p.health;
                side_t[i] = p.side_is_t();
                is_alive[i] = p.is_alive();
                pos[i] = p.position;
                yaw[i] = p.yaw_deg;
                pitch[i] = p.pitch_deg;

                if is_alive[i] && self.prev_alive[i] && !new_round {
                    let dv = vec3_sub(pos[i], self.prev_pos[i]);
                    let v = [dv[0] / dt_step, dv[1] / dt_step, dv[2] / dt_step];
                    if vec3_norm(v) <= 800.0 {
                        vel[i] = v;
                    }
                }
                if !is_alive[i] && self.prev_alive[i] {
                    self.death_ts[i] = now;
                    victims_kill.push(i);
                } else if is_alive[i] {
                    self.death_ts[i] = -1.0;
                }

                if !new_round {
                    if is_alive[i] && !p.active_weapon.is_empty() && p.active_weapon == self.prev_weapon[i] {
                        if let (Some(cur_a), Some(prev_a)) = (p.active_ammo_clip, self.prev_ammo[i]) {
                            if cur_a < prev_a {
                                for _ in 0..(prev_a - cur_a).min(10) {
                                    self.shots[i].push_back(now);
                                }
                            }
                        }
                    }
                    if self.prev_hp[i] > 0.0 && p.health < self.prev_hp[i] {
                        let dhp = self.prev_hp[i] - p.health.max(0.0);
                        self.dmg_taken[i].push_back((now, dhp));
                        victims_dmg.push((i, dhp));
                    }
                    if p.round_totaldmg > self.prev_round_dmg[i] {
                        let dd = p.round_totaldmg - self.prev_round_dmg[i];
                        self.dmg_dealt[i].push_back((now, dd));
                        self.cum_match_dmg[i] += dd as f64;
                        attackers_dmg.push(i);
                    }
                    if p.round_kills > self.prev_round_kills[i] {
                        for _ in 0..(p.round_kills - self.prev_round_kills[i]) {
                            self.kills[i].push_back(now);
                        }
                        killers.push(i);
                    }
                    if is_alive[i] && p.grenade_count < self.prev_grenade_count[i] {
                        self.util_throws[i].push_back(now);
                    }
                }
            }
            prune_ts(&mut self.shots[i], now, MAX_EVENT_AGE_S);
            prune_tv(&mut self.dmg_dealt[i], now, MAX_EVENT_AGE_S);
            prune_tv(&mut self.dmg_taken[i], now, MAX_EVENT_AGE_S);
            prune_ts(&mut self.kills[i], now, MAX_EVENT_AGE_S);
            prune_ts(&mut self.util_throws[i], now, MAX_EVENT_AGE_S);
        }

        if attackers_dmg.len() == 1 {
            let ai = attackers_dmg[0];
            for &(vi, dhp) in &victims_dmg {
                if ai != vi {
                    self.pair_dmg[ai][vi].push_back((now, dhp));
                }
            }
        }
        if killers.len() == 1 {
            let ai = killers[0];
            for &vi in &victims_kill {
                if ai != vi {
                    self.pair_kills[ai][vi].push_back(now);
                }
            }
        }

        self.sight.track_smokes(snap);
        let los = self.sight.signals(now, &pos, &vel, &is_alive, &side_t);
        for (eid, g) in &snap.grenades {
            if self.seen_grenade_ids.insert(eid.clone()) {
                if let Some(&owner_slot) = self.sid_to_slot.get(&g.owner) {
                    self.util_throws[owner_slot].push_back(now);
                }
            }
        }

        let bstate = snap.bomb.state.as_str();
        let is_planted = matches!(bstate, "planted" | "defusing" | "defused" | "exploded");
        if is_planted && self.bomb_plant_ts.is_none() {
            self.bomb_plant_ts = Some(if let Some(cd) = snap.bomb.countdown {
                now - (C4_TIMER_S - cd).max(0.0) as f64
            } else {
                now
            });
        } else if !is_planted && matches!(bstate, "carried" | "dropped" | "planting") {
            self.bomb_plant_ts = None;
        }

        let mut cur_bomb_xyz = snap.bomb.position;
        if cur_bomb_xyz.is_none() {
            for i in 0..N_PLAYERS {
                if is_alive[i] {
                    if let Some(p) = snap.players.get(&self.slot_to_sid[i]) {
                        if p.has_bomb {
                            cur_bomb_xyz = Some(pos[i]);
                            break;
                        }
                    }
                }
            }
        }
        if cur_bomb_xyz.is_some() {
            self.last_bomb_xyz = cur_bomb_xyz;
        } else {
            cur_bomb_xyz = self.last_bomb_xyz;
        }

        // Pairwise 3D geometry (distance, aim angles, closing speed)
        let mut dist_3d = [[0.0f32; N_PLAYERS]; N_PLAYERS];
        let mut aim_ij = [[180.0f32; N_PLAYERS]; N_PLAYERS];
        let mut closing = [[0.0f32; N_PLAYERS]; N_PLAYERS];
        let mut fwd_dirs = [[0.0f32; 3]; N_PLAYERS];
        let mut eyes = [[0.0f32; 3]; N_PLAYERS];
        let mut chests = [[0.0f32; 3]; N_PLAYERS];

        for i in 0..N_PLAYERS {
            fwd_dirs[i] = view_dir_unit(yaw[i], pitch[i]);
            eyes[i] = [pos[i][0], pos[i][1], pos[i][2] + EYE_HEIGHT_STAND];
            chests[i] = [pos[i][0], pos[i][1], pos[i][2] + TARGET_CHEST_HEIGHT];
        }

        for i in 0..N_PLAYERS {
            for j in 0..N_PLAYERS {
                if i == j {
                    continue;
                }
                let diff = vec3_sub(pos[j], pos[i]);
                let d = vec3_norm(diff);
                dist_3d[i][j] = d;
                let sd = d.max(1e-4);
                let dir_ij = [diff[0] / sd, diff[1] / sd, diff[2] / sd];
                let rel_v = vec3_sub(vel[i], vel[j]);
                closing[i][j] = vec3_dot(rel_v, dir_ij);

                let ad = vec3_sub(chests[j], eyes[i]);
                let an = vec3_norm(ad).max(1e-4);
                let au = [ad[0] / an, ad[1] / an, ad[2] / an];
                let cos_a = vec3_dot(fwd_dirs[i], au).clamp(-1.0, 1.0);
                aim_ij[i][j] = cos_a.acos() * (180.0 / PI);
            }
        }

        // Build X_edge (10, 10, 13)
        let mut x_edge = [[[0.0f32; EDGE_DIM]; N_PLAYERS]; N_PLAYERS];
        for i in 0..N_PLAYERS {
            for j in 0..N_PLAYERS {
                x_edge[i][j][EDGE_IS_SAME_TEAM] = if side_t[i] == side_t[j] { 1.0 } else { 0.0 };
                x_edge[i][j][EDGE_BOTH_ALIVE] = if is_alive[i] && is_alive[j] { 1.0 } else { 0.0 };
                let ld = dist_3d[i][j].ln_1p() / 8.5;
                x_edge[i][j][EDGE_LOG_DIST_3D] = ld;
                x_edge[i][j][EDGE_LOG_NAV_DIST] = ld;
                // All zero unless the model needs line of sight
                x_edge[i][j][EDGE_HAS_GEO_LOS] = los[i][j][0];
                x_edge[i][j][EDGE_HAS_CLEAR_LOS] = los[i][j][1];
                x_edge[i][j][EDGE_HAS_FUTURE_LOS_05] = los[i][j][2];
                x_edge[i][j][EDGE_HAS_FUTURE_LOS_10] = los[i][j][3];
                x_edge[i][j][EDGE_AIM_ANGLE_I_TO_J_NORM] = aim_ij[i][j] / 180.0;
                x_edge[i][j][EDGE_AIM_ANGLE_J_TO_I_NORM] = aim_ij[j][i] / 180.0;
                x_edge[i][j][EDGE_CLOSING_SPEED_NORM] = (closing[i][j] / 400.0).clamp(-2.0, 2.0);
                if i != j {
                    prune_tv(&mut self.pair_dmg[i][j], now, 5.0);
                    prune_ts(&mut self.pair_kills[i][j], now, 5.0);
                    if !self.pair_dmg[i][j].is_empty() {
                        x_edge[i][j][EDGE_RECENT_DMG_I_TO_J_3S] = sum_window(&self.pair_dmg[i][j], now, 3.0) / 100.0;
                    }
                    if count_window(&self.pair_kills[i][j], now, 3.0) > 0 {
                        x_edge[i][j][EDGE_I_KILLED_J_3S] = 1.0;
                    }
                }
            }
        }

        // Build X_player (10, 63)
        let n_alive_t = (0..N_PLAYERS).filter(|&i| is_alive[i] && side_t[i]).count();
        let n_alive_ct = (0..N_PLAYERS).filter(|&i| is_alive[i] && !side_t[i]).count();
        let mut x_player = [[0.0f32; PLAYER_DIM]; N_PLAYERS];
        let mut time_since_death = [0.0f32; N_PLAYERS];
        let mut anyone_planting = false;
        let mut anyone_defusing = false;
        let mut t_equip_sum = 0.0f32;
        let mut ct_equip_sum = 0.0f32;
        let default_ld = DEFAULT_DIST_HU.ln_1p() / 8.5;

        for i in 0..N_PLAYERS {
            let sid = &self.slot_to_sid[i];
            let p_opt = if sid.is_empty() { None } else { snap.players.get(sid) };
            let pf = &mut x_player[i];
            pf[P_IS_ALIVE] = if is_alive[i] { 1.0 } else { 0.0 };
            pf[P_SIDE_IS_T] = if side_t[i] { 1.0 } else { 0.0 };

            if let Some(p) = p_opt {
                if side_t[i] {
                    t_equip_sum += p.equip_value;
                } else {
                    ct_equip_sum += p.equip_value;
                }
                pf[P_MATCH_KILLS_NORM] = p.match_kills as f32 / 30.0;
                pf[P_MATCH_KD_SMOOTH] = (p.match_kills as f32 + 1.0) / (p.match_deaths as f32 + 1.0);
                pf[P_MATCH_ADR_NORM] = (self.cum_match_dmg[i] as f32 / snap.round_num.max(1) as f32) / 100.0;
            }

            if !is_alive[i] {
                if self.death_ts[i] >= 0.0 {
                    time_since_death[i] = (now - self.death_ts[i]).max(0.0) as f32;
                }
                let max_age_ln = (MAX_EVENT_AGE_S as f32).ln_1p();
                pf[P_LOG_TIME_SINCE_SHOT] = max_age_ln;
                pf[P_LOG_TIME_SINCE_DMG_DEALT] = max_age_ln;
                pf[P_LOG_TIME_SINCE_DMG_TAKEN] = max_age_ln;
                pf[P_LOG_TIME_SINCE_KILL] = max_age_ln;
                pf[P_LOG_MIN_ENEMY_DIST_3D] = default_ld;
                pf[P_LOG_SECOND_ENEMY_DIST_3D] = default_ld;
                pf[P_LOG_MIN_ENEMY_NAV_DIST] = default_ld;
                pf[P_MIN_AIM_ANGLE_TO_ENEMY] = 1.0;
                pf[P_MIN_ENEMY_AIM_ANGLE_TO_ME] = 1.0;
                pf[P_LOG_DIST_TO_BOMB_3D] = default_ld;
                pf[P_LOG_DIST_TO_BOMB_NAV] = default_ld;
                continue;
            }

            let Some(p) = p_opt else {
                continue;
            };
            let is_clutcher = (side_t[i] && n_alive_t == 1 && n_alive_ct >= 1)
                || (!side_t[i] && n_alive_ct == 1 && n_alive_t >= 1);
            let is_planting = bstate == "planting"
                && ((!snap.bomb.player_steamid.is_empty() && snap.bomb.player_steamid == p.steamid) || p.has_bomb);
            let is_defusing = bstate == "defusing"
                && ((!snap.bomb.player_steamid.is_empty() && snap.bomb.player_steamid == p.steamid)
                    || (!side_t[i]
                        && cur_bomb_xyz.map(|b| vec3_norm(vec3_sub(pos[i], b)) < 120.0).unwrap_or(false)));
            anyone_planting |= is_planting;
            anyone_defusing |= is_defusing;

            pf[P_HEALTH_NORM] = p.health / 100.0;
            pf[P_ARMOR_NORM] = p.armor / 100.0;
            pf[P_HAS_HELMET] = if p.helmet { 1.0 } else { 0.0 };
            pf[P_HAS_DEFUSER] = if p.defusekit { 1.0 } else { 0.0 };
            pf[P_HAS_BOMB] = if p.has_bomb { 1.0 } else { 0.0 };
            pf[P_IS_CLUTCHER] = if is_clutcher { 1.0 } else { 0.0 };
            pf[P_IS_PLANTING] = if is_planting { 1.0 } else { 0.0 };
            pf[P_IS_DEFUSING] = if is_defusing { 1.0 } else { 0.0 };
            pf[P_IS_IN_BOMB_ZONE] = if is_planting { 1.0 } else { 0.0 };

            let (vx, vy, vz) = (vel[i][0], vel[i][1], vel[i][2]);
            let spd_xy = (vx * vx + vy * vy).sqrt();
            let spd_3d = (vx * vx + vy * vy + vz * vz).sqrt();
            let yaw_rate = if self.prev_alive[i] && !new_round {
                angle_delta_deg(yaw[i], self.prev_yaw[i]) / (dt_step * 180.0)
            } else {
                0.0
            };
            pf[P_SPEED_NORM] = (spd_3d / 250.0).min(2.0);
            pf[P_SPEED_XY_NORM] = (spd_xy / 250.0).min(2.0);
            pf[P_VEL_Z_NORM] = (vz / 300.0).clamp(-2.0, 2.0);
            pf[P_IS_CROUCHED] = 0.0;
            pf[P_IS_WALKING] = if spd_xy > 15.0 && spd_xy < 145.0 { 1.0 } else { 0.0 };
            pf[P_IS_JUMPING] = if vz.abs() > 65.0 { 1.0 } else { 0.0 };
            pf[P_YAW_ANGULAR_SPEED] = yaw_rate.min(3.0);

            pf[P_WEP_SNIPER + p.active_weapon_cat.min(6)] = 1.0;
            pf[P_IS_SCOPED] = 0.0;
            pf[P_IS_RELOADING] = if p.is_reloading { 1.0 } else { 0.0 };
            pf[P_EQUIP_VALUE_NORM] = p.equip_value / 6000.0;
            pf[P_HAS_FLASH] = if p.has_flash { 1.0 } else { 0.0 };
            pf[P_HAS_SMOKE] = if p.has_smoke { 1.0 } else { 0.0 };
            pf[P_HAS_HE_OR_MOLLY] = if p.has_he_or_molly { 1.0 } else { 0.0 };

            pf[P_LOG_TIME_SINCE_SHOT] = last_age_ts(&self.shots[i], now).ln_1p();
            pf[P_SHOTS_05S] = (count_window(&self.shots[i], now, 0.5).min(10) as f32) / 5.0;
            pf[P_SHOTS_20S] = (count_window(&self.shots[i], now, 2.0).min(25) as f32) / 10.0;
            pf[P_LOG_TIME_SINCE_DMG_DEALT] = last_age_tv(&self.dmg_dealt[i], now).ln_1p();
            pf[P_DMG_DEALT_20S] = sum_window(&self.dmg_dealt[i], now, 2.0) / 100.0;
            pf[P_LOG_TIME_SINCE_DMG_TAKEN] = last_age_tv(&self.dmg_taken[i], now).ln_1p();
            pf[P_DMG_TAKEN_20S] = sum_window(&self.dmg_taken[i], now, 2.0) / 100.0;
            pf[P_LOG_TIME_SINCE_KILL] = last_age_ts(&self.kills[i], now).ln_1p();
            pf[P_KILLS_IN_ROUND] = p.round_kills as f32 / 5.0;
            pf[P_IS_MULTIKILL_STREAK] = if p.round_kills >= 2 { 1.0 } else { 0.0 };
            pf[P_IS_BLINDED] = if p.flashed >= 50.0 { 1.0 } else { 0.0 };
            pf[P_FLASH_DURATION] = (p.flashed / 255.0).min(1.5);
            pf[P_THREW_UTIL_15S] = if count_window(&self.util_throws[i], now, 1.5) > 0 { 1.0 } else { 0.0 };
            pf[P_FLASHED_ENEMY_20S] = 0.0;

            let mut enemy_dists: Vec<f32> = Vec::new();
            let mut min_aim_to = 180.0f32;
            let mut min_aim_from = 180.0f32;
            let mut max_close = f32::NEG_INFINITY;
            let mut mates_600 = 0usize;

            for j in 0..N_PLAYERS {
                if !is_alive[j] || i == j {
                    continue;
                }
                if side_t[j] != side_t[i] {
                    for (best, &v) in pf[P_HAS_GEO_LOS..=P_HAS_FUTURE_LOS_10].iter_mut().zip(&los[i][j]) {
                        *best = best.max(v);
                    }
                    enemy_dists.push(dist_3d[i][j]);
                    min_aim_to = min_aim_to.min(aim_ij[i][j]);
                    min_aim_from = min_aim_from.min(aim_ij[j][i]);
                    max_close = max_close.max(closing[i][j]);
                } else if dist_3d[i][j] < 600.0 {
                    mates_600 += 1;
                }
            }

            if !enemy_dists.is_empty() {
                enemy_dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let d1 = enemy_dists[0];
                let d2 = if enemy_dists.len() > 1 { enemy_dists[1] } else { d1 };
                pf[P_LOG_MIN_ENEMY_DIST_3D] = d1.ln_1p() / 8.5;
                pf[P_LOG_SECOND_ENEMY_DIST_3D] = d2.ln_1p() / 8.5;
                pf[P_LOG_MIN_ENEMY_NAV_DIST] = d1.ln_1p() / 8.5;
                pf[P_ENEMIES_WITHIN_800] = (enemy_dists.iter().filter(|&&d| d < 800.0).count() as f32) / 5.0;
                pf[P_ENEMIES_WITHIN_1600] = (enemy_dists.iter().filter(|&&d| d < 1600.0).count() as f32) / 5.0;
                pf[P_MIN_AIM_ANGLE_TO_ENEMY] = min_aim_to / 180.0;
                pf[P_MIN_ENEMY_AIM_ANGLE_TO_ME] = min_aim_from / 180.0;
                pf[P_MAX_CLOSING_SPEED] = (max_close / 400.0).clamp(-2.0, 2.0);
            } else {
                pf[P_LOG_MIN_ENEMY_DIST_3D] = default_ld;
                pf[P_LOG_SECOND_ENEMY_DIST_3D] = default_ld;
                pf[P_LOG_MIN_ENEMY_NAV_DIST] = default_ld;
                pf[P_MIN_AIM_ANGLE_TO_ENEMY] = 1.0;
                pf[P_MIN_ENEMY_AIM_ANGLE_TO_ME] = 1.0;
            }
            pf[P_TEAMMATES_WITHIN_600] = mates_600 as f32 / 4.0;

            if let Some(bxyz) = cur_bomb_xyz {
                let db = vec3_norm(vec3_sub(pos[i], bxyz));
                let ldb = db.ln_1p() / 8.5;
                pf[P_LOG_DIST_TO_BOMB_3D] = ldb;
                pf[P_LOG_DIST_TO_BOMB_NAV] = ldb;
            } else {
                pf[P_LOG_DIST_TO_BOMB_3D] = default_ld;
                pf[P_LOG_DIST_TO_BOMB_NAV] = default_ld;
            }
        }

        // Build X_global (17,)
        let mut x_global = [0.0f32; GLOBAL_DIM];
        let (elapsed_s, rem_s) = if snap.phase_name == "live" {
            if let Some(pe) = snap.phase_ends_in {
                let r = pe.clamp(0.0, ROUND_TIME_S);
                ((ROUND_TIME_S - r).max(0.0), r)
            } else {
                let e = (now - self.round_live_start_ts).max(0.0) as f32;
                (e, (ROUND_TIME_S - e).max(0.0))
            }
        } else {
            let e = (now - self.round_live_start_ts).max(0.0) as f32;
            (e, (ROUND_TIME_S - e).max(0.0))
        };

        x_global[G_TIME_SINCE_FREEZE_END] = (elapsed_s / ROUND_TIME_S).min(1.5);
        x_global[G_ROUND_TIME_REMAINING] = rem_s / ROUND_TIME_S;
        x_global[G_IS_BOMB_PLANTED] = if is_planted { 1.0 } else { 0.0 };
        if is_planted {
            let (bsince, brem) = if let Some(cd) = snap.bomb.countdown {
                let r = cd.clamp(0.0, C4_TIMER_S);
                ((C4_TIMER_S - r).max(0.0), r)
            } else if let Some(pt) = self.bomb_plant_ts {
                let s = (now - pt).max(0.0) as f32;
                (s, (C4_TIMER_S - s).max(0.0))
            } else {
                (0.0, C4_TIMER_S)
            };
            x_global[G_TIME_SINCE_PLANT] = (bsince / C4_TIMER_S).min(1.5);
            x_global[G_BOMB_TIME_REMAINING] = brem / C4_TIMER_S;
        }
        x_global[G_ANYONE_PLANTING] = if anyone_planting { 1.0 } else { 0.0 };
        x_global[G_ANYONE_DEFUSING] = if anyone_defusing { 1.0 } else { 0.0 };
        x_global[G_ALIVE_T_NORM] = n_alive_t as f32 / 5.0;
        x_global[G_ALIVE_CT_NORM] = n_alive_ct as f32 / 5.0;
        x_global[G_ALIVE_DIFF_NORM] = (n_alive_t as f32 - n_alive_ct as f32) / 5.0;
        x_global[G_IS_CLUTCH_ROUND] = if (n_alive_t == 1 && n_alive_ct >= 1) || (n_alive_ct == 1 && n_alive_t >= 1) {
            1.0
        } else {
            0.0
        };
        x_global[G_ROUND_NUM_NORM] = snap.round_num as f32 / 24.0;
        x_global[G_SCORE_DIFF_NORM] = ((snap.score_t - snap.score_ct) as f32 / 13.0).clamp(-1.5, 1.5);
        x_global[G_IS_PISTOL_ROUND] = if snap.round_num == 1 || snap.round_num == 13 { 1.0 } else { 0.0 };
        x_global[G_T_EQUIP_RATIO] = if t_equip_sum + ct_equip_sum > 0.0 {
            t_equip_sum / (t_equip_sum + ct_equip_sum)
        } else {
            0.5
        };

        // Update prev-step cache
        for i in 0..N_PLAYERS {
            self.prev_pos[i] = pos[i];
            self.prev_yaw[i] = yaw[i];
            self.prev_alive[i] = is_alive[i];
            if let Some(p) = snap.players.get(&self.slot_to_sid[i]) {
                self.prev_hp[i] = p.health;
                self.prev_ammo[i] = p.active_ammo_clip;
                self.prev_weapon[i] = p.active_weapon.clone();
                self.prev_round_kills[i] = p.round_kills;
                self.prev_round_dmg[i] = p.round_totaldmg;
                self.prev_grenade_count[i] = p.grenade_count;
            }
        }

        let observed_idx = self
            .sid_to_slot
            .get(&snap.observed_steamid)
            .map(|&i| i as i32)
            .unwrap_or(-1);

        OnlineStepFeatures {
            dt_step,
            round_num: snap.round_num,
            round_phase: snap.round_phase.clone(),
            new_round,
            slot_steamids: self.slot_to_sid.clone(),
            slot_names: self.slot_names.clone(),
            slot_teams: self.slot_teams.clone(),
            slot_observer_keys: slot_obs_keys,
            slot_weapons,
            slot_health,
            observed_idx,
            x_player,
            x_edge,
            x_global,
            is_alive,
            time_since_death,
            has_line_of_sight: self.sight.is_ready(),
        }
    }
}
