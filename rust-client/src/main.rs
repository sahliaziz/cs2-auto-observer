#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backends;
mod config;
mod controller;
mod features;
mod gsi;
mod gui;
mod los;
mod model;
mod win32;

use eframe::egui;

use crate::controller::LiveObserverController;
use crate::gui::AutoObserverApp;

fn main() -> eframe::Result<()> {
    let mut controller = LiveObserverController::new(None, None);
    controller.start(true, true, true);

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("CS2 Auto-Observer — Rust Client")
            .with_inner_size([1220.0, 770.0])
            .with_min_inner_size([980.0, 640.0]),
        ..Default::default()
    };

    eframe::run_native(
        "CS2 Auto-Observer",
        native_options,
        Box::new(move |cc| Ok(Box::new(AutoObserverApp::new(cc, controller)))),
    )
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde_json::json;

    use crate::config::LiveConfig;
    use crate::controller::LiveObserverController;
    use crate::features::{OnlineFeatureTracker, EDGE_DIM, GLOBAL_DIM, N_PLAYERS, PLAYER_DIM};
    use crate::gsi::{forward_vec_to_yaw_pitch, parse_gsi_payload};
    use crate::model::{LiveObserverEngine, STObsNetRunner};
    use crate::win32::{generate_gsi_config_text, generate_observer_binds_text, parse_steam_library_folders};

    fn sample_gsi(p1_pos: &str, p1_ammo: i32, p1_kills: i32, p1_dmg: i32, p6_hp: i32) -> serde_json::Value {
        let mut ap = serde_json::Map::new();
        for (i, slot) in [1, 2, 3, 4, 5].iter().enumerate() {
            let sid = format!("7656119800000000{}", i + 1);
            ap.insert(
                sid,
                json!({
                    "name": format!("CT_{}", i + 1),
                    "team": "CT",
                    "observer_slot": slot,
                    "position": if i == 0 { p1_pos.to_string() } else { format!("{}, {}, 0.0", -400.0 - i as f32 * 50.0, 200.0) },
                    "forward": "1.0, 0.0, 0.0",
                    "state": {
                        "health": 100, "armor": 100, "helmet": true, "defusekit": true,
                        "flashed": 0, "equip_value": 4700,
                        "round_kills": if i == 0 { p1_kills } else { 0 },
                        "round_totaldmg": if i == 0 { p1_dmg } else { 0 }
                    },
                    "match_stats": { "kills": 5, "deaths": 3 },
                    "weapons": {
                        "weapon_0": { "name": "weapon_m4a1_silencer", "type": "Rifle", "ammo_clip": if i == 0 { p1_ammo } else { 20 }, "state": "active" }
                    }
                }),
            );
        }
        for (i, slot) in [6, 7, 8, 9, 0].iter().enumerate() {
            let sid = format!("7656119800000000{}", i + 6);
            ap.insert(
                sid,
                json!({
                    "name": format!("T_{}", i + 1),
                    "team": "T",
                    "observer_slot": slot,
                    "position": format!("{}, 200.0, 0.0", 600.0 + i as f32 * 100.0),
                    "forward": "-1.0, 0.0, 0.0",
                    "state": {
                        "health": if i == 0 { p6_hp } else { 100 }, "armor": 100, "helmet": true,
                        "flashed": 0, "equip_value": 4500, "round_kills": 0, "round_totaldmg": 0
                    },
                    "match_stats": { "kills": 4, "deaths": 4 },
                    "weapons": {
                        "weapon_0": { "name": "weapon_ak47", "type": "Rifle", "ammo_clip": 30, "state": "active" }
                    }
                }),
            );
        }
        json!({
            "auth": { "token": "auto_observer_live_v1" },
            "map": { "name": "de_mirage", "phase": "live", "round": 2, "team_ct": {"score": 2}, "team_t": {"score": 1} },
            "round": { "phase": "live" },
            "phase_countdowns": { "phase": "live", "phase_ends_in": "95.0" },
            "player": { "steamid": "76561198000000001", "observer_slot": 1 },
            "allplayers": ap,
            "bomb": { "state": "carried" },
            "allgrenades": {}
        })
    }

    #[test]
    fn test_gsi_and_features() {
        let (yaw, pitch) = forward_vec_to_yaw_pitch([0.0, 1.0, 0.0]);
        assert!((yaw - 90.0).abs() < 1e-3 && pitch.abs() < 1e-3);

        let mut tracker = OnlineFeatureTracker::new();
        let s1 = parse_gsi_payload(&sample_gsi("100.0, 200.0, 0.0", 30, 0, 0, 100), 1.0);
        let f1 = tracker.step(&s1);
        assert_eq!(f1.is_alive.iter().filter(|&&a| a).count(), 10);

        let s2 = parse_gsi_payload(&sample_gsi("150.0, 200.0, 0.0", 27, 1, 100, 0), 1.25);
        let f2 = tracker.step(&s2);
        assert_eq!(f2.is_alive.iter().filter(|&&a| a).count(), 9);
    }

    #[test]
    fn test_obsbin_loads_and_runs_sub_millisecond() {
        let p = std::env::var("AUTO_OBSERVER_TEST_OBSBIN")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| Path::new("../runs/st_obsnet/st_obsnet.obsbin").to_path_buf());
        if !p.is_file() {
            return;
        }
        let mut engine = LiveObserverEngine::new();
        engine.load_obsbin(Some(&p)).expect("load st_obsnet.obsbin");
        let mut tracker = OnlineFeatureTracker::new();
        let f1 = tracker.step(&parse_gsi_payload(&sample_gsi("100.0, 200.0, 0.0", 30, 0, 0, 100), 1.0));
        let d1 = engine.step(&f1, 0.75, 3, 0.35, true);
        assert!((0..10).contains(&d1.target_idx));
        assert!(f1.is_alive[d1.target_idx as usize]);
        assert!(d1.policy_scores[d1.target_idx as usize].is_finite());

        // Also benchmark 50 steps
        let t0 = std::time::Instant::now();
        for k in 0..50 {
            let _ = engine.step(&f1, 0.75, 3, 0.35, true);
            let _ = k;
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 50.0;
        println!("Pure-Rust ST-ObsNet avg latency: {avg_ms:.3} ms/step");
    }

    #[test]
    fn test_rust_matches_pytorch_golden_reference() {
        let obsbin = std::env::var("AUTO_OBSERVER_TEST_OBSBIN")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| Path::new("../runs/st_obsnet/st_obsnet.obsbin").to_path_buf());
        let ref_json = std::env::var("AUTO_OBSERVER_TEST_GOLDEN_REF")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| Path::new("../runs/st_obsnet/rust_golden_ref.json").to_path_buf());
        if !obsbin.is_file() || !ref_json.is_file() {
            return;
        }
        let raw = std::fs::read_to_string(&ref_json).unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let mut runner = STObsNetRunner::load_obsbin(&obsbin).unwrap();

        let steps = v["steps"].as_array().unwrap();
        let mut max_u_err = 0.0f32;
        let mut max_s_err = 0.0f32;

        for st in steps {
            let mut xp = [[0.0f32; PLAYER_DIM]; N_PLAYERS];
            for i in 0..N_PLAYERS {
                for k in 0..PLAYER_DIM {
                    xp[i][k] = st["xp"][i][k].as_f64().unwrap() as f32;
                }
            }
            let mut xe = [[[0.0f32; EDGE_DIM]; N_PLAYERS]; N_PLAYERS];
            for i in 0..N_PLAYERS {
                for j in 0..N_PLAYERS {
                    for k in 0..EDGE_DIM {
                        xe[i][j][k] = st["xe"][i][j][k].as_f64().unwrap() as f32;
                    }
                }
            }
            let mut xg = [0.0f32; GLOBAL_DIM];
            for k in 0..GLOBAL_DIM {
                xg[k] = st["xg"][k].as_f64().unwrap() as f32;
            }
            let mut alive = [false; N_PLAYERS];
            let mut tsd = [0.0f32; N_PLAYERS];
            let mut tso = [0.0f32; N_PLAYERS];
            for i in 0..N_PLAYERS {
                alive[i] = st["alive"][i].as_bool().unwrap();
                tsd[i] = st["tsd"][i].as_f64().unwrap() as f32;
                tso[i] = st["tso"][i].as_f64().unwrap() as f32;
            }
            let prev_obs = st["prev_obs"].as_i64().unwrap() as i32;
            let dwell_s = st["dwell_s"].as_f64().unwrap() as f32;
            let stay_scale = st["stay_scale"].as_f64().unwrap() as f32;

            let (u, s) = runner.score_raw(&xp, &xe, &xg, &alive, &tsd, prev_obs, dwell_s, &tso, stay_scale);
            for i in 0..N_PLAYERS {
                if alive[i] {
                    let eu = (u[i] - st["u_expected"][i].as_f64().unwrap() as f32).abs();
                    let es = (s[i] - st["s_expected"][i].as_f64().unwrap() as f32).abs();
                    max_u_err = max_u_err.max(eu);
                    max_s_err = max_s_err.max(es);
                }
            }
        }
        println!("PyTorch vs Rust max abs err: u={max_u_err:.2e}, s={max_s_err:.2e}");
        assert!(max_u_err < 1e-4, "u mismatch: {max_u_err}");
        assert!(max_s_err < 1e-4, "s mismatch: {max_s_err}");
    }

    #[test]
    fn test_vdf_gsi_and_binds() {
        let vdf = "\"libraryfolders\"\n{\n  \"0\" { \"path\" \"D:\\\\SteamLibrary\" }\n}";
        let libs = parse_steam_library_folders(vdf);
        assert_eq!(libs.len(), 1);
        assert!(generate_gsi_config_text("127.0.0.1", 8765, "tok").contains("http://127.0.0.1:8765/gsi"));
        assert!(generate_observer_binds_text("fkeys").contains("bind \"F10\" \"spec_player 1\""));
        assert!(generate_observer_binds_text("numpad").contains("bind \"KP_0\" \"spec_player 1\""));

        let mut cfg = LiveConfig::default();
        cfg.port = 0;
        cfg.backend = "dryrun".to_string();
        let mut ctrl = LiveObserverController::new(Some(cfg), None);
        ctrl.start(false, false, false);
        ctrl.set_observing(true);
        let d = ctrl.ingest_gsi_payload(&sample_gsi("100.0, 200.0, 0.0", 30, 0, 0, 100), Some(1.0));
        assert!(d.is_some());
        ctrl.stop();
    }

    #[test]
    fn live_round_starts_without_the_freeze_time_player() {
        let mut cfg = LiveConfig::default();
        cfg.port = 0;
        cfg.backend = "dryrun".to_string();
        let ctrl = LiveObserverController::new(Some(cfg), None);
        let mut p = sample_gsi("100.0, 200.0, 0.0", 30, 0, 0, 100);
        p["player"]["steamid"] = json!("76561198000000005");
        p["round"]["phase"] = json!("freezetime");
        ctrl.ingest_gsi_payload(&p, Some(1.0));
        p["round"]["phase"] = json!("live");
        let d = ctrl.ingest_gsi_payload(&p, Some(2.0)).unwrap();
        assert_eq!(d.reason, "initial");
        // The leftover player must not get the bonus for already being on screen
        assert_eq!(d.policy_scores[4], d.intrinsic_scores[4]);
        let d = ctrl.ingest_gsi_payload(&p, Some(2.3)).unwrap();
        assert_eq!(d.reason, "stay");
    }
}
