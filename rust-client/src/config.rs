//! Persistent configuration and local `.obsbin` model auto-discovery.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

pub fn default_slot_keys(preset: &str) -> HashMap<String, String> {
    let mut m = HashMap::new();
    match preset {
        "fkeys" => {
            for i in 1..=9 {
                m.insert(i.to_string(), format!("f{i}"));
            }
            m.insert("0".to_string(), "f10".to_string());
        }
        "numpad" => {
            for i in 0..=9 {
                m.insert(i.to_string(), format!("num{i}"));
            }
        }
        _ => {
            for i in 0..=9 {
                m.insert(i.to_string(), i.to_string());
            }
        }
    }
    m
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LiveConfig {
    pub host: String,
    pub port: u16,
    pub gsi_token: String,

    pub model_path: String,

    pub backend: String,    // "keypress" | "netcon" | "dryrun"
    pub key_preset: String, // "fkeys" | "numpad" | "toprow"
    pub netcon_host: String,
    pub netcon_port: u16,
    pub require_cs2_focus: bool,
    pub switch_cooldown_ms: u64,
    pub slot_keys: HashMap<String, String>,

    pub stay_scale: f32,
    pub min_dwell_steps: usize,
    pub min_dwell_bonus: f32,
    pub instant_switch_on_death: bool,
    pub step_hz: f32,

    pub cs2_cfg_dir: String,
}

impl Default for LiveConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8765,
            gsi_token: "auto_observer_live_v1".to_string(),
            model_path: String::new(),
            backend: "netcon".to_string(),
            key_preset: "fkeys".to_string(),
            netcon_host: "127.0.0.1".to_string(),
            netcon_port: 2121,
            require_cs2_focus: true,
            switch_cooldown_ms: 250,
            slot_keys: default_slot_keys("fkeys"),
            stay_scale: 1.0,
            min_dwell_steps: 3,
            min_dwell_bonus: 0.35,
            instant_switch_on_death: true,
            step_hz: 4.0,
            cs2_cfg_dir: String::new(),
        }
    }
}

pub fn default_config_path() -> PathBuf {
    if let Some(proj) = ProjectDirs::from("", "", "AutoObserver") {
        return proj.config_dir().join("rust_config.json");
    }
    PathBuf::from("auto_observer_rust_config.json")
}

pub fn load_config(path: Option<&Path>) -> LiveConfig {
    let p = path
        .map(PathBuf::from)
        .unwrap_or_else(default_config_path);
    if let Ok(raw) = fs::read_to_string(&p) {
        if let Ok(cfg) = serde_json::from_str::<LiveConfig>(&raw) {
            return cfg;
        }
    }
    LiveConfig::default()
}

pub fn save_config(cfg: &LiveConfig, path: Option<&Path>) -> Result<PathBuf, String> {
    let p = path
        .map(PathBuf::from)
        .unwrap_or_else(default_config_path);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }
    let body = serde_json::to_string_pretty(cfg).map_err(|e| format!("serialize failed: {e}"))?;
    fs::write(&p, body).map_err(|e| format!("write failed: {e}"))?;
    Ok(p)
}

#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub path: PathBuf,
    pub label: String,
}

fn scan_dir_for_obsbin(dir: &Path, root: &Path, depth: usize, out: &mut Vec<DiscoveredModel>) {
    if depth > 4 || !dir.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let name = entry.file_name().to_string_lossy().to_lowercase();
            if matches!(name.as_str(), ".git" | "target" | ".venv" | "node_modules" | "vods" | "demos") {
                continue;
            }
            scan_dir_for_obsbin(&p, root, depth + 1, out);
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("obsbin"))
            .unwrap_or(false)
        {
            let label = p
                .strip_prefix(root)
                .map(|r| r.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| p.to_string_lossy().to_string());
            if !out.iter().any(|m| m.path == p) {
                out.push(DiscoveredModel { path: p, label });
            }
        }
    }
}

pub fn discover_obsbin_models() -> Vec<DiscoveredModel> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        if let Some(parent) = cwd.parent() {
            roots.push(parent.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            roots.push(d.to_path_buf());
            if let Some(p1) = d.parent() {
                roots.push(p1.to_path_buf());
                if let Some(p2) = p1.parent() {
                    roots.push(p2.to_path_buf());
                    if let Some(p3) = p2.parent() {
                        roots.push(p3.to_path_buf());
                    }
                }
            }
        }
    }

    let mut out: Vec<DiscoveredModel> = Vec::new();
    let subdirs = ["runs", "models", "auto_observer_work", "."];
    for root in &roots {
        for sub in subdirs {
            let target = if sub == "." { root.clone() } else { root.join(sub) };
            let max_d = if sub == "." { 0 } else { 4 };
            if sub == "." {
                if let Ok(rd) = fs::read_dir(&target) {
                    for entry in rd.flatten() {
                        let p = entry.path();
                        if p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("obsbin")).unwrap_or(false) {
                            let label = p.file_name().unwrap_or_default().to_string_lossy().to_string();
                            if !out.iter().any(|m| m.path == p) {
                                out.push(DiscoveredModel { path: p, label });
                            }
                        }
                    }
                }
            } else {
                let _ = max_d;
                scan_dir_for_obsbin(&target, root, 0, &mut out);
            }
        }
    }
    out
}
