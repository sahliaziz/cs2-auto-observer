//! Thread-safe coordinator: tiny_http GSI listener, CS2 process poller, global hotkey, and live inference loop.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use chrono::Local;
use serde_json::Value;

use crate::backends::{SwitchBackend, SwitchResult};
use crate::config::{
    default_slot_keys, discover_obsbin_models, load_config, save_config, DiscoveredModel,
    LiveConfig,
};
use crate::features::{OnlineFeatureTracker, OnlineStepFeatures, N_PLAYERS};
use crate::gsi::{parse_gsi_payload, GsiSnapshot};
use crate::model::{LiveObserverEngine, ObserverDecision};
use crate::win32::{
    get_cs2_process_status, get_gsi_install_status, install_gsi_config, install_observer_binds,
    is_azerty_keyboard_layout, Cs2ProcessStatus, GlobalHotkeyHandle, GsiInstallStatus,
};

#[derive(Debug, Clone)]
pub struct LogEntry {
    pub time: String,
    pub message: String,
}

#[derive(Debug, Clone)]
pub struct UiPlayer {
    pub idx: usize,
    pub name: String,
    pub team: String,
    pub observer_slot: i32,
    pub health: i32,
    pub weapon: String,
    pub is_alive: bool,
    pub intrinsic: Option<f32>,
    pub policy: Option<f32>,
    pub is_model_target: bool,
    pub is_gsi_observed: bool,
}

#[derive(Debug, Clone)]
pub struct UiSnapshot {
    pub cs2: Cs2ProcessStatus,
    pub gsi_connected: bool,
    pub gsi_packets: u64,
    pub gsi_is_spectator: bool,
    pub gsi_port: u16,
    pub gsi_cfg: GsiInstallStatus,

    pub model_name: String,
    pub model_is_neural: bool,
    pub model_path: String,
    pub model_error: String,

    pub observing_active: bool,
    pub backend: String,
    pub backend_status: String,
    pub key_preset: String,
    pub azerty_detected: bool,
    pub hotkey_registered: bool,
    pub stay_scale: f32,
    pub min_dwell_steps: usize,
    pub instant_switch_on_death: bool,
    pub require_cs2_focus: bool,
    pub netcon_port: u16,

    pub map_name: String,
    pub map_phase: String,
    pub round_num: i32,
    pub round_phase: String,
    pub score_ct: i32,
    pub score_t: i32,
    pub bomb_state: String,
    pub bomb_countdown: Option<f32>,
    pub phase_ends_in: Option<f32>,

    pub decision: Option<ObserverDecision>,
    pub players: Vec<UiPlayer>,
    pub logs: Vec<LogEntry>,
}

struct SharedState {
    config: LiveConfig,
    config_path: Option<PathBuf>,
    tracker: OnlineFeatureTracker,
    engine: LiveObserverEngine,
    backend: SwitchBackend,

    observing_active: bool,
    model_error: String,
    proc_status: Cs2ProcessStatus,
    gsi_cfg_status: GsiInstallStatus,

    start_instant: Instant,
    last_gsi_instant: Option<Instant>,
    next_infer_ts: f64,
    gsi_packets: u64,
    last_snap: Option<GsiSnapshot>,
    last_feat: Option<OnlineStepFeatures>,
    last_decision: Option<ObserverDecision>,
    last_switch: Option<SwitchResult>,
    logs: VecDeque<LogEntry>,
    bound_port: u16,
}

impl SharedState {
    fn log(&mut self, msg: impl Into<String>) {
        let ts = Local::now().format("%H:%M:%S").to_string();
        self.logs.push_front(LogEntry {
            time: ts,
            message: msg.into(),
        });
        while self.logs.len() > 60 {
            self.logs.pop_back();
        }
    }

    fn rebuild_backend(&mut self) {
        self.backend = match self.config.backend.as_str() {
            "netcon" => SwitchBackend::new_netcon(
                self.config.netcon_host.clone(),
                self.config.netcon_port,
                self.config.switch_cooldown_ms,
            ),
            "dryrun" => SwitchBackend::new_dryrun(),
            _ => SwitchBackend::new_keypress(
                self.config.slot_keys.clone(),
                self.config.require_cs2_focus,
                self.config.switch_cooldown_ms,
            ),
        };
    }

    fn refresh_gsi_cfg_status(&mut self) {
        let ov = if self.config.cs2_cfg_dir.trim().is_empty() {
            None
        } else {
            Some(self.config.cs2_cfg_dir.as_str())
        };
        self.gsi_cfg_status = get_gsi_install_status(
            &self.config.host,
            self.bound_port,
            &self.config.gsi_token,
            ov,
            self.proc_status.exe_path.as_deref(),
        );
    }
}

pub struct LiveObserverController {
    inner: Arc<Mutex<SharedState>>,
    stop_flag: Arc<AtomicBool>,
    hotkey: Option<GlobalHotkeyHandle>,
    http_server: Option<Arc<tiny_http::Server>>,
}

impl LiveObserverController {
    pub fn new(config_override: Option<LiveConfig>, config_path: Option<PathBuf>) -> Self {
        let cfg = config_override.unwrap_or_else(|| load_config(config_path.as_deref()));
        let bound_port = cfg.port;
        let backend = match cfg.backend.as_str() {
            "netcon" => SwitchBackend::new_netcon(cfg.netcon_host.clone(), cfg.netcon_port, cfg.switch_cooldown_ms),
            "dryrun" => SwitchBackend::new_dryrun(),
            _ => SwitchBackend::new_keypress(cfg.slot_keys.clone(), cfg.require_cs2_focus, cfg.switch_cooldown_ms),
        };
        let proc_status = get_cs2_process_status();
        let ov = if cfg.cs2_cfg_dir.trim().is_empty() {
            None
        } else {
            Some(cfg.cs2_cfg_dir.as_str())
        };
        let gsi_cfg_status = get_gsi_install_status(
            &cfg.host,
            bound_port,
            &cfg.gsi_token,
            ov,
            proc_status.exe_path.as_deref(),
        );

        let shared = SharedState {
            config: cfg,
            config_path,
            tracker: OnlineFeatureTracker::new(),
            engine: LiveObserverEngine::new(),
            backend,
            observing_active: false,
            model_error: String::new(),
            proc_status,
            gsi_cfg_status,
            start_instant: Instant::now(),
            last_gsi_instant: None,
            next_infer_ts: 0.0,
            gsi_packets: 0,
            last_snap: None,
            last_feat: None,
            last_decision: None,
            last_switch: None,
            logs: VecDeque::new(),
            bound_port,
        };

        Self {
            inner: Arc::new(Mutex::new(shared)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            hotkey: None,
            http_server: None,
        }
    }

    pub fn bound_port(&self) -> u16 {
        self.inner.lock().unwrap().bound_port
    }

    pub fn start(&mut self, enable_hotkey: bool, enable_poll: bool, auto_load: bool) {
        self.start_http_server();

        if enable_poll {
            let inner = self.inner.clone();
            let stop = self.stop_flag.clone();
            thread::spawn(move || {
                let mut tick: u64 = 0;
                while !stop.load(Ordering::SeqCst) {
                    let st = get_cs2_process_status();
                    {
                        let mut g = inner.lock().unwrap();
                        let was_running = g.proc_status.running;
                        g.proc_status = st.clone();
                        if tick % 10 == 0 || st.running != was_running {
                            g.refresh_gsi_cfg_status();
                        }
                        if st.running && !was_running {
                            g.log(format!("Detected CS2 running (PID {})", st.pid.unwrap_or(0)));
                        } else if !st.running && was_running {
                            g.log("CS2 closed");
                        }
                    }
                    tick += 1;
                    thread::sleep(Duration::from_millis(500));
                }
            });
        }

        if enable_hotkey {
            let inner = self.inner.clone();
            self.hotkey = Some(GlobalHotkeyHandle::start(move || {
                let mut g = inner.lock().unwrap();
                g.observing_active = !g.observing_active;
                let msg = if g.observing_active {
                    "Observing STARTED (hotkey)"
                } else {
                    "Observing PAUSED (hotkey)"
                };
                g.log(msg);
            }));
        }

        if auto_load {
            self.auto_load_initial_model();
        }
    }

    fn start_http_server(&mut self) {
        let (host, start_port) = {
            let g = self.inner.lock().unwrap();
            (g.config.host.clone(), g.config.port)
        };

        let mut server_opt = None;
        if start_port == 0 {
            if let Ok(s) = tiny_http::Server::http(format!("{host}:0")) {
                server_opt = Some(s);
            }
        } else {
            for p in start_port..start_port.saturating_add(10) {
                if let Ok(s) = tiny_http::Server::http(format!("{host}:{p}")) {
                    server_opt = Some(s);
                    break;
                }
            }
        }

        let Some(server) = server_opt else {
            self.inner
                .lock()
                .unwrap()
                .log(format!("ERROR: Could not bind GSI HTTP server near {host}:{start_port}"));
            return;
        };

        let actual_port = server.server_addr().to_ip().map(|a| a.port()).unwrap_or(start_port);
        {
            let mut g = self.inner.lock().unwrap();
            g.bound_port = actual_port;
            g.refresh_gsi_cfg_status();
            g.log(format!("GSI listener ready on http://{host}:{actual_port}/gsi"));
        }

        let server_arc = Arc::new(server);
        self.http_server = Some(server_arc.clone());
        let inner = self.inner.clone();
        let stop = self.stop_flag.clone();

        thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                match server_arc.recv_timeout(Duration::from_millis(200)) {
                    Ok(Some(mut req)) => {
                        let url = req.url().split('?').next().unwrap_or("/").to_string();
                        if *req.method() == tiny_http::Method::Post && (url == "/gsi" || url == "/") {
                            let mut body = String::new();
                            if req.as_reader().read_to_string(&mut body).is_ok() {
                                if let Ok(val) = serde_json::from_str::<Value>(&body) {
                                    ingest_payload_inner(&inner, &val, None);
                                }
                            }
                            let _ = req.respond(tiny_http::Response::from_string("OK"));
                        } else if *req.method() == tiny_http::Method::Get && (url == "/health" || url == "/api/state") {
                            let _ = req.respond(tiny_http::Response::from_string("{\"ok\":true}"));
                        } else {
                            let _ = req.respond(tiny_http::Response::empty(404));
                        }
                    }
                    Ok(None) => continue,
                    Err(_) => break,
                }
            }
        });
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(hk) = &self.hotkey {
            hk.stop();
        }
        if let Some(srv) = &self.http_server {
            srv.unblock();
        }
    }

    fn auto_load_initial_model(&self) {
        let saved = self.inner.lock().unwrap().config.model_path.clone();
        if !saved.trim().is_empty() && Path::new(&saved).is_file() {
            let _ = self.load_model(Some(Path::new(&saved)), false);
            return;
        }
        let discovered = discover_obsbin_models();
        if let Some(first) = discovered.first() {
            let _ = self.load_model(Some(&first.path), true);
        }
    }

    pub fn load_model(&self, path: Option<&Path>, apply_defaults: bool) -> Result<(), String> {
        let mut g = self.inner.lock().unwrap();
        g.model_error.clear();
        match g.engine.load_obsbin(path) {
            Ok((def_stay, def_dwell)) => {
                g.config.model_path = g.engine.model_path();
                if apply_defaults && g.engine.is_neural() {
                    g.config.stay_scale = def_stay;
                    g.config.min_dwell_steps = def_dwell;
                }
                let _ = save_config(&g.config, g.config_path.as_deref());
                let name = g.engine.model_name();
                g.log(format!("Loaded {name} (pure Rust CPU)"));
                Ok(())
            }
            Err(e) => {
                g.model_error = e.clone();
                g.log(format!("Model load failed: {e}"));
                Err(e)
            }
        }
    }

    /// Invoke `scripts/export_rust_model.py` to convert a PyTorch `st_obsnet.pt` + `norm_stats.npz` into `.obsbin`.
    pub fn convert_pt_to_obsbin(&self, pt_path: &Path, norm_stats_path: Option<&Path>) -> Result<PathBuf, String> {
        let mut script_cand = PathBuf::from("scripts/export_rust_model.py");
        if !script_cand.is_file() {
            if let Ok(cwd) = std::env::current_dir() {
                if let Some(parent) = cwd.parent() {
                    let alt = parent.join("scripts/export_rust_model.py");
                    if alt.is_file() {
                        script_cand = alt;
                    }
                }
            }
        }
        if !script_cand.is_file() {
            return Err("Could not find scripts/export_rust_model.py".to_string());
        }
        let out_path = pt_path.with_extension("obsbin");
        let mut cmd = Command::new("python");
        cmd.arg(&script_cand).arg(pt_path).arg("--out").arg(&out_path);
        if let Some(ns) = norm_stats_path {
            cmd.arg("--norm-stats").arg(ns);
        }
        let output = cmd.output().map_err(|e| format!("Failed to launch python: {e}"))?;
        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            return Err(format!("Export failed: {}", err.trim()));
        }
        self.load_model(Some(&out_path), true)?;
        Ok(out_path)
    }

    pub fn set_observing(&self, active: bool) {
        let mut g = self.inner.lock().unwrap();
        g.observing_active = active;
        g.log(if active { "Observing STARTED" } else { "Observing PAUSED" });
    }

    pub fn toggle_observing(&self) {
        let mut g = self.inner.lock().unwrap();
        g.observing_active = !g.observing_active;
        let msg = if g.observing_active {
            "Observing STARTED"
        } else {
            "Observing PAUSED"
        };
        g.log(msg);
    }

    pub fn set_backend(&self, backend: &str) {
        let mut g = self.inner.lock().unwrap();
        g.config.backend = backend.to_string();
        g.rebuild_backend();
        let _ = save_config(&g.config, g.config_path.as_deref());
    }

    pub fn set_key_preset(&self, preset: &str) {
        let mut g = self.inner.lock().unwrap();
        g.config.key_preset = preset.to_string();
        g.config.slot_keys = default_slot_keys(preset);
        g.rebuild_backend();
        let _ = save_config(&g.config, g.config_path.as_deref());
        let ov = if g.config.cs2_cfg_dir.trim().is_empty() {
            None
        } else {
            Some(g.config.cs2_cfg_dir.as_str())
        };
        if let Ok(bf) = install_observer_binds(preset, ov, g.proc_status.exe_path.as_deref()) {
            g.log(format!("Updated {} ({preset})", bf.display()));
        }
    }

    pub fn set_tuning(
        &self,
        stay_scale: f32,
        min_dwell_steps: usize,
        instant_switch_on_death: bool,
        require_cs2_focus: bool,
        netcon_port: u16,
    ) {
        let mut g = self.inner.lock().unwrap();
        let rebuild = g.config.require_cs2_focus != require_cs2_focus
            || g.config.netcon_port != netcon_port;
        g.config.stay_scale = stay_scale;
        g.config.min_dwell_steps = min_dwell_steps;
        g.config.instant_switch_on_death = instant_switch_on_death;
        g.config.require_cs2_focus = require_cs2_focus;
        g.config.netcon_port = netcon_port;
        if rebuild {
            g.rebuild_backend();
        }
        let _ = save_config(&g.config, g.config_path.as_deref());
    }

    pub fn install_gsi(&self, cfg_dir_override: Option<String>) -> Result<(PathBuf, bool), String> {
        let mut g = self.inner.lock().unwrap();
        if let Some(ov) = cfg_dir_override {
            g.config.cs2_cfg_dir = ov.trim().to_string();
            let _ = save_config(&g.config, g.config_path.as_deref());
        }
        let ov = if g.config.cs2_cfg_dir.trim().is_empty() {
            None
        } else {
            Some(g.config.cs2_cfg_dir.as_str())
        };
        let res = install_gsi_config(
            &g.config.host,
            g.bound_port,
            &g.config.gsi_token,
            ov,
            g.proc_status.exe_path.as_deref(),
        );
        if let Ok((ref p, restart)) = res {
            let _ = install_observer_binds(&g.config.key_preset, ov, g.proc_status.exe_path.as_deref());
            g.refresh_gsi_cfg_status();
            let note = if restart { " (restart CS2 once to activate)" } else { "" };
            g.log(format!("Installed GSI config -> {}{note}", p.display()));
        } else if let Err(ref e) = res {
            g.log(format!("GSI install error: {e}"));
        }
        res
    }

    pub fn install_binds(&self) -> Result<PathBuf, String> {
        let mut g = self.inner.lock().unwrap();
        let ov = if g.config.cs2_cfg_dir.trim().is_empty() {
            None
        } else {
            Some(g.config.cs2_cfg_dir.as_str())
        };
        let res = install_observer_binds(&g.config.key_preset, ov, g.proc_status.exe_path.as_deref());
        match &res {
            Ok(p) => g.log(format!("Installed binds -> {} (run `exec auto_observer` in CS2)", p.display())),
            Err(e) => g.log(format!("Binds install error: {e}")),
        }
        res
    }

    pub fn test_switch(&self, observer_slot: i32) {
        let mut g = self.inner.lock().unwrap();
        let res = g
            .backend
            .switch_to(observer_slot, &format!("Test Slot {observer_slot}"), true);
        let detail = res.detail.clone();
        g.last_switch = Some(res);
        g.log(format!("Test switch: {detail}"));
    }

    pub fn discover_models(&self) -> Vec<DiscoveredModel> {
        discover_obsbin_models()
    }

    pub fn ingest_gsi_payload(&self, payload: &Value, timestamp: Option<f64>) -> Option<ObserverDecision> {
        ingest_payload_inner(&self.inner, payload, timestamp)
    }

    pub fn ui_snapshot(&self) -> UiSnapshot {
        let g = self.inner.lock().unwrap();
        let gsi_connected = g
            .last_gsi_instant
            .map(|t| t.elapsed() < Duration::from_secs(5))
            .unwrap_or(false);
        let snap = g.last_snap.as_ref();
        let feat = g.last_feat.as_ref();
        let dec = g.last_decision.as_ref();

        let mut players = Vec::new();
        if let Some(f) = feat {
            for i in 0..N_PLAYERS {
                if f.slot_steamids[i].is_empty() {
                    continue;
                }
                let u_val = dec.map(|d| d.intrinsic_scores[i]).unwrap_or(-1e9);
                let s_val = dec.map(|d| d.policy_scores[i]).unwrap_or(-1e9);
                players.push(UiPlayer {
                    idx: i,
                    name: f.slot_names[i].clone(),
                    team: f.slot_teams[i].clone(),
                    observer_slot: f.slot_observer_keys[i],
                    health: f.slot_health[i].round() as i32,
                    weapon: f.slot_weapons[i].clone(),
                    is_alive: f.is_alive[i],
                    intrinsic: if u_val > -1e8 { Some(u_val) } else { None },
                    policy: if s_val > -1e8 { Some(s_val) } else { None },
                    is_model_target: dec.map(|d| d.target_idx == i as i32).unwrap_or(false),
                    is_gsi_observed: f.observed_idx == i as i32,
                });
            }
        }

        UiSnapshot {
            cs2: g.proc_status.clone(),
            gsi_connected,
            gsi_packets: g.gsi_packets,
            gsi_is_spectator: snap.map(|s| s.is_spectator).unwrap_or(false),
            gsi_port: g.bound_port,
            gsi_cfg: g.gsi_cfg_status.clone(),
            model_name: g.engine.model_name(),
            model_is_neural: g.engine.is_neural(),
            model_path: g.engine.model_path(),
            model_error: if g.model_error.is_empty() {
                line_of_sight_warning(&g)
            } else {
                g.model_error.clone()
            },
            observing_active: g.observing_active,
            backend: g.config.backend.clone(),
            backend_status: g.backend.status_text(),
            key_preset: g.config.key_preset.clone(),
            azerty_detected: is_azerty_keyboard_layout(),
            hotkey_registered: self
                .hotkey
                .as_ref()
                .map(|h| h.registered.load(Ordering::SeqCst))
                .unwrap_or(false),
            stay_scale: g.config.stay_scale,
            min_dwell_steps: g.config.min_dwell_steps,
            instant_switch_on_death: g.config.instant_switch_on_death,
            require_cs2_focus: g.config.require_cs2_focus,
            netcon_port: g.config.netcon_port,
            map_name: snap.map(|s| s.map_name.clone()).unwrap_or_default(),
            map_phase: snap.map(|s| s.map_phase.clone()).unwrap_or_default(),
            round_num: snap.map(|s| s.round_num).unwrap_or(0),
            round_phase: snap.map(|s| s.round_phase.clone()).unwrap_or_default(),
            score_ct: snap.map(|s| s.score_ct).unwrap_or(0),
            score_t: snap.map(|s| s.score_t).unwrap_or(0),
            bomb_state: snap.map(|s| s.bomb.state.clone()).unwrap_or_default(),
            bomb_countdown: snap.and_then(|s| s.bomb.countdown),
            phase_ends_in: snap.and_then(|s| s.phase_ends_in),
            decision: g.last_decision.clone(),
            players,
            logs: g.logs.iter().cloned().collect(),
        }
    }
}

/// When the next step is due. Counting from the due time instead of the packet's own time keeps the
/// average at `step_hz`, the rate the model was trained at, however the packets are spaced.
fn next_step_due(due: f64, now: f64, interval: f64, restart: bool) -> f64 {
    if restart || now - due >= interval {
        now + interval
    } else {
        due + interval
    }
}

fn line_of_sight_warning(g: &SharedState) -> String {
    let warning = g.tracker.sight.warning();
    match (warning.is_empty(), g.engine.has_fallback()) {
        (true, _) => String::new(),
        (false, true) => format!("{warning}. Using the model without it."),
        (false, false) => format!("{warning}. Picks will be worse, use another model."),
    }
}

fn ingest_payload_inner(
    inner: &Arc<Mutex<SharedState>>,
    payload: &Value,
    timestamp_override: Option<f64>,
) -> Option<ObserverDecision> {
    let mut g = inner.lock().unwrap();
    if let Some(tok) = payload.get("auth").and_then(|a| a.get("token")).and_then(|v| v.as_str()) {
        if tok != g.config.gsi_token {
            return None;
        }
    }
    let now = timestamp_override.unwrap_or_else(|| g.start_instant.elapsed().as_secs_f64());
    let snap = parse_gsi_payload(payload, now);

    g.last_gsi_instant = Some(Instant::now());
    g.gsi_packets += 1;
    let is_spec = snap.is_spectator && !snap.players.is_empty();
    if !is_spec {
        g.last_snap = Some(snap);
        return None;
    }

    let min_interval = 1.0 / (g.config.step_hz.max(1.0) as f64);
    let cur_obs = g.engine.cur_obs;
    let obs_died = if let Some(prev_f) = &g.last_feat {
        if cur_obs >= 0 && (cur_obs as usize) < N_PLAYERS {
            let idx = cur_obs as usize;
            let sid = &prev_f.slot_steamids[idx];
            prev_f.is_alive[idx]
                && snap.players.get(sid).map(|p| !p.is_alive()).unwrap_or(false)
        } else {
            false
        }
    } else {
        false
    };

    let force_step = g.last_feat.is_none()
        || g.last_feat.as_ref().map(|f| f.round_num != snap.round_num || f.round_phase != snap.round_phase).unwrap_or(true)
        || obs_died;

    if !force_step && now < g.next_infer_ts {
        g.last_snap = Some(snap);
        return g.last_decision.clone();
    }

    let (needs_los, model_path) = (g.engine.needs_line_of_sight(), g.engine.model_path());
    if let Some(msg) = g.tracker.sight.prepare(needs_los, &model_path, &snap.map_name) {
        g.log(msg);
    }
    let feat = g.tracker.step(&snap);
    let stay_scale = g.config.stay_scale;
    let min_dwell_steps = g.config.min_dwell_steps;
    let min_dwell_bonus = g.config.min_dwell_bonus;
    let instant_death = g.config.instant_switch_on_death;

    let decision = g.engine.step(&feat, stay_scale, min_dwell_steps, min_dwell_bonus, instant_death);

    let should_actuate = g.observing_active
        && decision.target_idx >= 0
        && decision.target_observer_slot >= 0
        && snap.round_phase != "freezetime";

    if should_actuate {
        let needs_send = decision.switched
            || (feat.observed_idx >= 0 && feat.observed_idx != decision.target_idx);
        if needs_send {
            let res = g
                .backend
                .switch_to(decision.target_observer_slot, &decision.target_name, false);
            let should_log = res.sent || g.backend.name() == "dryrun";
            if should_log {
                g.log(format!(
                    "[{}] {} ({}, {:.2}ms) — {}",
                    decision.target_observer_slot,
                    decision.target_name,
                    decision.reason,
                    decision.latency_ms,
                    res.detail
                ));
            }
            g.last_switch = Some(res);
        }
    }

    g.next_infer_ts = next_step_due(g.next_infer_ts, now, min_interval, force_step);
    g.last_snap = Some(snap);
    g.last_feat = Some(feat);
    g.last_decision = Some(decision.clone());
    Some(decision)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn steps_per_second(packet_gap: f64) -> f64 {
        let (mut due, mut steps) = (0.0, 0);
        for k in 0..(100.0 / packet_gap) as usize {
            let now = 50.0 + k as f64 * packet_gap;
            if k == 0 || now >= due {
                due = next_step_due(due, now, 0.25, k == 0);
                steps += 1;
            }
        }
        steps as f64 / 100.0
    }

    #[test]
    fn keeps_four_steps_a_second() {
        for gap in [0.05, 0.1, 0.15, 0.175, 0.2, 0.24] {
            let rate = steps_per_second(gap);
            assert!((rate - 4.0).abs() < 0.1, "{rate} steps a second with packets every {gap} s");
        }
        // Slower packets: use every one, and don't rush to catch up after a pause
        assert!((steps_per_second(0.4) - 2.5).abs() < 0.1);
        assert_eq!(next_step_due(10.0, 15.0, 0.25, false), 15.25);
    }
}
