//! Native 60 FPS dark esports desktop GUI built with `eframe`/`egui`.

use std::time::Duration;

use eframe::egui::{
    self, Align, Color32, CornerRadius, FontId, Frame, Layout, Margin, RichText, Sense, Stroke,
    Vec2,
};

use crate::config::DiscoveredModel;
use crate::controller::{LiveObserverController, UiPlayer, UiSnapshot};

const BG_ROOT: Color32 = Color32::from_rgb(13, 17, 23);
const BG_CARD: Color32 = Color32::from_rgb(22, 27, 34);
const BG_ROW: Color32 = Color32::from_rgb(28, 35, 45);
const BG_ROW_ACTIVE: Color32 = Color32::from_rgb(23, 53, 38);
const BG_ROW_DEAD: Color32 = Color32::from_rgb(18, 22, 28);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(43, 53, 69);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(240, 246, 252);
const TEXT_MUTED: Color32 = Color32::from_rgb(139, 148, 158);
const ACCENT_CT: Color32 = Color32::from_rgb(78, 161, 255);
const ACCENT_T: Color32 = Color32::from_rgb(245, 166, 35);
const ACCENT_GREEN: Color32 = Color32::from_rgb(34, 197, 94);
const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
const ACCENT_RED: Color32 = Color32::from_rgb(239, 68, 68);
const ACCENT_BLUE: Color32 = Color32::from_rgb(59, 130, 246);

pub struct AutoObserverApp {
    controller: LiveObserverController,
    discovered: Vec<DiscoveredModel>,
    selected_model_idx: usize, // 0 = Heuristic, 1.. = discovered
    test_slot: i32,
    netcon_port_buf: String,
    status_toast: Option<(String, bool)>,
}

impl AutoObserverApp {
    pub fn new(cc: &eframe::CreationContext<'_>, controller: LiveObserverController) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = BG_ROOT;
        visuals.window_fill = BG_CARD;
        visuals.extreme_bg_color = Color32::from_rgb(15, 20, 28);
        visuals.widgets.noninteractive.bg_fill = BG_CARD;
        visuals.widgets.inactive.bg_fill = Color32::from_rgb(38, 50, 68);
        visuals.widgets.hovered.bg_fill = Color32::from_rgb(52, 68, 92);
        cc.egui_ctx.set_visuals(visuals);

        let discovered = controller.discover_models();
        let snap = controller.ui_snapshot();
        let mut selected_model_idx = 0;
        if !snap.model_path.is_empty() {
            if let Some(pos) = discovered
                .iter()
                .position(|m| m.path.to_string_lossy() == snap.model_path)
            {
                selected_model_idx = pos + 1;
            }
        } else if !discovered.is_empty() {
            selected_model_idx = 1;
        }

        Self {
            netcon_port_buf: snap.netcon_port.to_string(),
            controller,
            discovered,
            selected_model_idx,
            test_slot: 1,
            status_toast: None,
        }
    }

    fn render_pill(ui: &mut egui::Ui, text: &str, bg: Color32, fg: Color32) {
        Frame::NONE
            .fill(bg)
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(10, 4))
            .show(ui, |ui| {
                ui.label(RichText::new(text).color(fg).strong().size(11.5));
            });
    }

    fn render_player_row(ui: &mut egui::Ui, p: Option<&UiPlayer>, team_color: Color32, s_min: f32, s_max: f32) {
        let (bg, border) = match p {
            Some(pl) if pl.is_model_target => (BG_ROW_ACTIVE, ACCENT_GREEN),
            Some(pl) if pl.is_gsi_observed => (if pl.is_alive { BG_ROW } else { BG_ROW_DEAD }, ACCENT_BLUE),
            Some(pl) if pl.is_alive => (BG_ROW, BORDER_SUBTLE),
            _ => (BG_ROW_DEAD, BORDER_SUBTLE),
        };

        Frame::NONE
            .fill(bg)
            .stroke(Stroke::new(1.0_f32, border))
            .corner_radius(CornerRadius::same(7))
            .inner_margin(Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let Some(pl) = p else {
                    ui.label(RichText::new("Waiting for player...").color(Color32::from_rgb(75, 85, 99)).size(12.0));
                    ui.add_space(16.0);
                    return;
                };

                // Top row: [slot] Name ... Weapon + CAM badge
                ui.horizontal(|ui| {
                    let slot_txt = if (0..=9).contains(&pl.observer_slot) {
                        pl.observer_slot.to_string()
                    } else {
                        "?".to_string()
                    };
                    let (s_bg, s_fg) = if pl.is_model_target {
                        (ACCENT_GREEN, Color32::from_rgb(5, 46, 22))
                    } else if pl.is_alive {
                        (Color32::from_rgb(38, 50, 68), TEXT_PRIMARY)
                    } else {
                        (Color32::from_rgb(24, 31, 41), Color32::from_rgb(90, 100, 115))
                    };
                    Frame::NONE
                        .fill(s_bg)
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(6, 1))
                        .show(ui, |ui| {
                            ui.label(RichText::new(slot_txt).color(s_fg).strong().size(11.0));
                        });

                    let name_col = if pl.is_alive { TEXT_PRIMARY } else { Color32::from_rgb(107, 114, 128) };
                    ui.label(RichText::new(&pl.name).color(name_col).strong().size(12.5));

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if pl.is_model_target {
                            let tag = if pl.is_gsi_observed { "ON AIR" } else { "TARGET" };
                            Frame::NONE
                                .fill(ACCENT_GREEN)
                                .corner_radius(CornerRadius::same(4))
                                .inner_margin(Margin::symmetric(5, 1))
                                .show(ui, |ui| {
                                    ui.label(RichText::new(tag).color(Color32::from_rgb(5, 46, 22)).strong().size(10.0));
                                });
                        } else if pl.is_gsi_observed {
                            Frame::NONE
                                .fill(ACCENT_BLUE)
                                .corner_radius(CornerRadius::same(4))
                                .inner_margin(Margin::symmetric(5, 1))
                                .show(ui, |ui| {
                                    ui.label(RichText::new("IN-CAM").color(TEXT_PRIMARY).strong().size(10.0));
                                });
                        }
                        if pl.is_alive {
                            ui.label(RichText::new(pl.weapon.to_uppercase()).color(TEXT_MUTED).size(10.5));
                        } else {
                            ui.label(RichText::new("DEAD").color(ACCENT_RED).strong().size(10.5));
                        }
                    });
                });

                ui.add_space(4.0);

                // Bottom row: HP bar + watchability score bar + numeric s/u
                ui.horizontal(|ui| {
                    let hp = pl.health.clamp(0, 100);
                    let hp_col = if !pl.is_alive {
                        Color32::from_rgb(75, 85, 99)
                    } else if hp >= 60 {
                        ACCENT_GREEN
                    } else if hp >= 25 {
                        ACCENT_AMBER
                    } else {
                        ACCENT_RED
                    };
                    ui.label(
                        RichText::new(format!("{hp:3} HP"))
                            .color(hp_col)
                            .font(FontId::monospace(11.0)),
                    );

                    // HP bar
                    let hp_frac = if pl.is_alive { hp as f32 / 100.0 } else { 0.0 };
                    Self::draw_mini_bar(ui, 62.0, 6.0, hp_frac, team_color);

                    // Policy score bar
                    let score_txt = match (pl.is_alive, pl.policy, pl.intrinsic) {
                        (true, Some(pol), Some(intr)) => {
                            let span = (s_max - s_min).max(1e-3);
                            let frac = ((pol - s_min) / span).clamp(0.05, 1.0);
                            let bar_col = if pl.is_model_target { ACCENT_GREEN } else { team_color };
                            let avail = (ui.available_width() - 92.0).max(30.0);
                            Self::draw_mini_bar(ui, avail, 6.0, frac, bar_col);
                            format!("s:{pol:+.1} u:{intr:+.1}")
                        }
                        _ => {
                            let avail = (ui.available_width() - 92.0).max(30.0);
                            Self::draw_mini_bar(ui, avail, 6.0, 0.0, BORDER_SUBTLE);
                            String::new()
                        }
                    };
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(score_txt)
                                .color(if pl.is_model_target { TEXT_PRIMARY } else { TEXT_MUTED })
                                .font(FontId::monospace(10.0)),
                        );
                    });
                });
            });
    }

    fn draw_mini_bar(ui: &mut egui::Ui, width: f32, height: f32, frac: f32, color: Color32) {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::same(3), Color32::from_rgb(15, 20, 28));
        if frac > 0.0 {
            let mut fill = rect;
            fill.set_width(rect.width() * frac.clamp(0.0, 1.0));
            p.rect_filled(fill, CornerRadius::same(3), color);
        }
    }
}

impl eframe::App for AutoObserverApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Refresh at ~8 Hz while open (tiny CPU cost, instant feedback)
        ctx.request_repaint_after(Duration::from_millis(125));
        let snap: UiSnapshot = self.controller.ui_snapshot();

        // 1. Top Header Bar
        egui::TopBottomPanel::top("header")
            .frame(Frame::NONE.fill(BG_CARD).inner_margin(Margin::symmetric(16, 10)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new("CS2 AUTO-OBSERVER  [RUST]")
                                .color(TEXT_PRIMARY)
                                .strong()
                                .size(17.0),
                        );
                        ui.label(
                            RichText::new("Pure-Rust ST-ObsNet Director  •  Global Hotkey: Ctrl+Shift+F9")
                                .color(TEXT_MUTED)
                                .size(11.0),
                        );
                    });

                    ui.add_space(16.0);

                    // CS2 Pill
                    if snap.cs2.running && snap.cs2.focused {
                        Self::render_pill(ui, "CS2: Running (Focused)", Color32::from_rgb(20, 83, 45), Color32::from_rgb(134, 239, 172));
                    } else if snap.cs2.running {
                        Self::render_pill(ui, "CS2: Running (Unfocused)", Color32::from_rgb(120, 53, 15), Color32::from_rgb(253, 230, 138));
                    } else {
                        Self::render_pill(ui, "CS2: Not Running", Color32::from_rgb(33, 38, 45), TEXT_MUTED);
                    }

                    // GSI Pill
                    if snap.gsi_connected && snap.gsi_is_spectator {
                        Self::render_pill(
                            ui,
                            &format!("GSI: Live ({} pkts)", snap.gsi_packets),
                            Color32::from_rgb(20, 83, 45),
                            Color32::from_rgb(134, 239, 172),
                        );
                    } else if snap.gsi_connected {
                        Self::render_pill(ui, "GSI: Connected (Not Spectating)", Color32::from_rgb(120, 53, 15), Color32::from_rgb(253, 230, 138));
                    } else {
                        Self::render_pill(
                            ui,
                            &format!("GSI: Waiting (:{} )", snap.gsi_port),
                            Color32::from_rgb(33, 38, 45),
                            TEXT_MUTED,
                        );
                    }

                    // Model Pill
                    if !snap.model_error.is_empty() {
                        Self::render_pill(ui, "Model: Error", Color32::from_rgb(127, 29, 29), Color32::from_rgb(254, 202, 202));
                    } else if snap.model_is_neural {
                        Self::render_pill(
                            ui,
                            &format!("Model: {}", snap.model_name),
                            Color32::from_rgb(20, 83, 45),
                            Color32::from_rgb(134, 239, 172),
                        );
                    } else {
                        Self::render_pill(ui, "Model: Heuristic", Color32::from_rgb(30, 58, 138), Color32::from_rgb(191, 219, 254));
                    }

                    // Right-aligned Start / Pause button
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (btn_txt, btn_bg, btn_fg) = if snap.observing_active {
                            ("PAUSE OBSERVING", ACCENT_RED, TEXT_PRIMARY)
                        } else {
                            ("START OBSERVING", ACCENT_GREEN, Color32::from_rgb(5, 46, 22))
                        };
                        let btn = egui::Button::new(RichText::new(btn_txt).color(btn_fg).strong().size(13.0))
                            .fill(btn_bg)
                            .min_size(Vec2::new(168.0, 38.0))
                            .corner_radius(CornerRadius::same(7));
                        if ui.add(btn).clicked() {
                            self.controller.toggle_observing();
                        }
                    });
                });
            });

        // 2. Right Sidebar Controls
        egui::SidePanel::right("sidebar")
            .resizable(false)
            .exact_width(340.0)
            .frame(
                Frame::NONE
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(Margin::same(12)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    // ---- 1. Model Loader ----
                    ui.label(RichText::new("1. OBSERVER MODEL").color(TEXT_PRIMARY).strong().size(12.5));
                    ui.add_space(4.0);

                    let current_label = if self.selected_model_idx == 0 {
                        "Heuristic Fallback".to_string()
                    } else {
                        self.discovered
                            .get(self.selected_model_idx - 1)
                            .map(|m| m.label.clone())
                            .unwrap_or_else(|| "Heuristic Fallback".to_string())
                    };
                    egui::ComboBox::from_id_salt("model_combo")
                        .selected_text(current_label)
                        .width(ui.available_width())
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.selected_model_idx, 0, "Heuristic Fallback");
                            for (i, m) in self.discovered.iter().enumerate() {
                                ui.selectable_value(&mut self.selected_model_idx, i + 1, &m.label);
                            }
                        });

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui.button("Load").clicked() {
                            let res = if self.selected_model_idx == 0 {
                                self.controller.load_model(None, true)
                            } else if let Some(m) = self.discovered.get(self.selected_model_idx - 1) {
                                self.controller.load_model(Some(&m.path), true)
                            } else {
                                Ok(())
                            };
                            match res {
                                Ok(()) => self.status_toast = Some(("Model loaded.".into(), true)),
                                Err(e) => self.status_toast = Some((e, false)),
                            }
                        }
                        if ui.button("Browse .obsbin...").clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("ST-ObsNet Bundle", &["obsbin"])
                                .pick_file()
                            {
                                match self.controller.load_model(Some(&p), true) {
                                    Ok(()) => {
                                        self.discovered = self.controller.discover_models();
                                        self.status_toast = Some(("Loaded .obsbin model.".into(), true));
                                    }
                                    Err(e) => self.status_toast = Some((e, false)),
                                }
                            }
                        }
                        if ui.button("Scan").clicked() {
                            self.discovered = self.controller.discover_models();
                        }
                    });

                    ui.add_space(4.0);
                    if ui
                        .add_sized([ui.available_width(), 26.0], egui::Button::new("Convert PyTorch .pt -> .obsbin..."))
                        .clicked()
                    {
                        if let Some(pt) = rfd::FileDialog::new()
                            .add_filter("PyTorch Checkpoint", &["pt", "pth"])
                            .pick_file()
                        {
                            let ns = rfd::FileDialog::new()
                                .set_title("Select norm_stats.npz (Cancel to auto-detect)")
                                .add_filter("NormStats", &["npz"])
                                .pick_file();
                            match self.controller.convert_pt_to_obsbin(&pt, ns.as_deref()) {
                                Ok(out) => {
                                    self.discovered = self.controller.discover_models();
                                    self.status_toast = Some((format!("Exported & loaded {}", out.display()), true));
                                }
                                Err(e) => self.status_toast = Some((e, false)),
                            }
                        }
                    }

                    if !snap.model_error.is_empty() {
                        ui.label(RichText::new(&snap.model_error).color(ACCENT_RED).size(11.0));
                    } else {
                        ui.label(RichText::new(format!("Active: {}", snap.model_name)).color(TEXT_MUTED).size(11.0));
                    }

                    ui.separator();

                    // ---- 2. Camera Control Mode ----
                    ui.label(RichText::new("2. CAMERA CONTROL MODE").color(TEXT_PRIMARY).strong().size(12.5));
                    ui.add_space(4.0);

                    ui.horizontal(|ui| {
                        for (id, label) in [("netcon", "Netcon"), ("keypress", "Key Presses"), ("dryrun", "Dry-Run")] {
                            let active = snap.backend == id;
                            let btn = egui::Button::new(
                                RichText::new(label)
                                    .color(if active { TEXT_PRIMARY } else { TEXT_MUTED })
                                    .strong(),
                            )
                            .fill(if active { ACCENT_BLUE } else { Color32::from_rgb(33, 41, 54) });
                            if ui.add(btn).clicked() {
                                self.controller.set_backend(id);
                            }
                        }
                    });
                    ui.label(RichText::new(&snap.backend_status).color(TEXT_MUTED).size(11.0));

                    ui.add_space(6.0);
                    let mut focus_only = snap.require_cs2_focus;
                    let mut stay = snap.stay_scale;
                    let mut dwell = snap.min_dwell_steps;
                    let mut death_sw = snap.instant_switch_on_death;
                    let mut nc_port = snap.netcon_port;
                    let mut changed = false;

                    if snap.backend == "keypress" {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Key Preset:").color(TEXT_MUTED).size(11.5));
                            let cur_p = match snap.key_preset.as_str() {
                                "fkeys" => "F-Keys (F1-F10)",
                                "numpad" => "Numpad (KP 0-9)",
                                _ => "Top Row (1-0)",
                            };
                            egui::ComboBox::from_id_salt("preset_combo")
                                .selected_text(cur_p)
                                .show_ui(ui, |ui| {
                                    for (pid, plbl) in [
                                        ("fkeys", "F-Keys (F1-F10)"),
                                        ("numpad", "Numpad (KP 0-9)"),
                                        ("toprow", "Top Row (1-0)"),
                                    ] {
                                        if ui.selectable_label(snap.key_preset == pid, plbl).clicked() {
                                            self.controller.set_key_preset(pid);
                                        }
                                    }
                                });
                        });
                        if ui
                            .add_sized([ui.available_width(), 24.0], egui::Button::new("Install CS2 Binds (exec auto_observer)"))
                            .clicked()
                        {
                            match self.controller.install_binds() {
                                Ok(p) => self.status_toast = Some((format!("Wrote {} — run `exec auto_observer` in CS2", p.display()), true)),
                                Err(e) => self.status_toast = Some((e, false)),
                            }
                        }
                        if snap.azerty_detected && snap.key_preset == "toprow" {
                            ui.label(
                                RichText::new("AZERTY detected: use F-Keys or Numpad + `exec auto_observer` so keys aren't sent as & é -.")
                                    .color(ACCENT_AMBER)
                                    .size(10.5),
                            );
                        }
                        if ui.checkbox(&mut focus_only, "Only send keys when CS2 is focused").changed() {
                            changed = true;
                        }
                    }

                    if snap.backend == "netcon" {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Netcon Port (-netconport):").color(TEXT_MUTED).size(11.5));
                            if ui
                                .add(egui::TextEdit::singleline(&mut self.netcon_port_buf).desired_width(68.0))
                                .lost_focus()
                            {
                                if let Ok(parsed) = self.netcon_port_buf.trim().parse::<u16>() {
                                    nc_port = parsed;
                                    changed = true;
                                }
                            }
                        });
                        ui.label(
                            RichText::new("Uses `spec_player \"<Name>\"` directly (AZERTY-safe, works unfocused).")
                                .color(Color32::from_rgb(134, 239, 172))
                                .size(10.5),
                        );
                    }

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Test slot:").color(TEXT_MUTED).size(11.5));
                        egui::ComboBox::from_id_salt("test_slot_combo")
                            .selected_text(self.test_slot.to_string())
                            .width(56.0)
                            .show_ui(ui, |ui| {
                                for s in [1, 2, 3, 4, 5, 6, 7, 8, 9, 0] {
                                    ui.selectable_value(&mut self.test_slot, s, s.to_string());
                                }
                            });
                        if ui.button("Test Switch").clicked() {
                            self.controller.test_switch(self.test_slot);
                        }
                    });

                    ui.separator();

                    // ---- 3. Live Observer Feel ----
                    ui.label(RichText::new("3. OBSERVER FEEL (LIVE)").color(TEXT_PRIMARY).strong().size(12.5));
                    ui.add_space(4.0);

                    if ui
                        .add(egui::Slider::new(&mut stay, 0.25..=2.50).step_by(0.05).text("Stickiness"))
                        .changed()
                    {
                        changed = true;
                    }
                    let mut dwell_u32 = dwell as u32;
                    let dwell_lbl = format!("Min Dwell ({:.2}s)", dwell as f32 * 0.25);
                    if ui
                        .add(egui::Slider::new(&mut dwell_u32, 0..=10).text(dwell_lbl))
                        .changed()
                    {
                        dwell = dwell_u32 as usize;
                        changed = true;
                    }
                    if ui.checkbox(&mut death_sw, "Instant switch when observed player dies").changed() {
                        changed = true;
                    }

                    if changed {
                        self.controller.set_tuning(stay, dwell, death_sw, focus_only, nc_port);
                    }

                    ui.separator();

                    // ---- 4. CS2 GSI Integration ----
                    ui.label(RichText::new("4. CS2 GSI INTEGRATION").color(TEXT_PRIMARY).strong().size(12.5));
                    ui.add_space(4.0);
                    if snap.gsi_cfg.up_to_date {
                        ui.label(
                            RichText::new(format!("Ready: {}", snap.gsi_cfg.cfg_file.as_deref().unwrap_or("")))
                                .color(Color32::from_rgb(134, 239, 172))
                                .size(10.5),
                        );
                    } else if let Some(dir) = &snap.gsi_cfg.cs2_cfg_dir {
                        ui.label(
                            RichText::new(format!("Detected: {dir} (click Install)"))
                                .color(ACCENT_AMBER)
                                .size(10.5),
                        );
                    } else {
                        ui.label(
                            RichText::new("CS2 cfg folder not found automatically. Click Cfg Dir...")
                                .color(ACCENT_AMBER)
                                .size(10.5),
                        );
                    }
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui.button("Install / Update GSI Config").clicked() {
                            match self.controller.install_gsi(None) {
                                Ok((p, restart)) => {
                                    let extra = if restart { " — restart CS2 once!" } else { "" };
                                    self.status_toast = Some((format!("Installed {}{extra}", p.display()), true));
                                }
                                Err(e) => self.status_toast = Some((e, false)),
                            }
                        }
                        if ui.button("Cfg Dir...").clicked() {
                            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                let s = dir.to_string_lossy().to_string();
                                match self.controller.install_gsi(Some(s)) {
                                    Ok((p, _)) => self.status_toast = Some((format!("Installed {}", p.display()), true)),
                                    Err(e) => self.status_toast = Some((e, false)),
                                }
                            }
                        }
                    });

                    if let Some((msg, ok)) = &self.status_toast {
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(msg)
                                .color(if *ok { Color32::from_rgb(134, 239, 172) } else { ACCENT_RED })
                                .size(11.0),
                        );
                    }
                });
            });

        // 3. Main Center Panel (Setup Banner + Match Banner + CT/T Boards + Live Log)
        egui::CentralPanel::default()
            .frame(Frame::NONE.fill(BG_ROOT).inner_margin(Margin::same(12)))
            .show(ctx, |ui| {
                // Setup banner if GSI config not installed/up-to-date
                if !snap.gsi_cfg.installed || !snap.gsi_cfg.up_to_date {
                    Frame::NONE
                        .fill(Color32::from_rgb(31, 41, 55))
                        .stroke(Stroke::new(1.0_f32, ACCENT_AMBER))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("First-time setup: Install the CS2 GSI config so CS2 streams live match data to this client.")
                                        .color(Color32::from_rgb(253, 230, 138))
                                        .size(12.0),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let btn = egui::Button::new(
                                        RichText::new("1-Click Install GSI Config")
                                            .color(Color32::from_rgb(28, 25, 23))
                                            .strong(),
                                    )
                                    .fill(ACCENT_AMBER);
                                    if ui.add(btn).clicked() {
                                        let _ = self.controller.install_gsi(None);
                                    }
                                });
                            });
                        });
                    ui.add_space(8.0);
                }

                // Match Banner Card
                Frame::NONE
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let headline = if snap.gsi_connected && !snap.map_name.is_empty() {
                                let ph = if !snap.round_phase.is_empty() {
                                    snap.round_phase.to_uppercase()
                                } else {
                                    snap.map_phase.to_uppercase()
                                };
                                format!("{}  •  Round {} ({ph})", snap.map_name, snap.round_num)
                            } else if snap.gsi_connected && !snap.gsi_is_spectator {
                                "GSI Connected — Waiting for Spectator / GOTV / Demo".to_string()
                            } else {
                                "Waiting for CS2 Match Feed...".to_string()
                            };
                            ui.label(RichText::new(headline).color(TEXT_PRIMARY).strong().size(14.5));

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("CT {}  :  {} T", snap.score_ct, snap.score_t))
                                        .color(TEXT_PRIMARY)
                                        .strong()
                                        .size(15.0),
                                );
                            });
                        });

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let mut parts = vec![format!("Mode: {}", snap.backend_status)];
                            if (snap.bomb_state == "planted" || snap.bomb_state == "defusing")
                                && snap.bomb_countdown.is_some()
                            {
                                parts.push(format!(
                                    "BOMB {} ({:.1}s)",
                                    snap.bomb_state.to_uppercase(),
                                    snap.bomb_countdown.unwrap_or(0.0)
                                ));
                            } else if let Some(pe) = snap.phase_ends_in {
                                parts.push(format!("Clock: {pe:.1}s"));
                            }
                            if let Some(d) = &snap.decision {
                                parts.push(format!("{:.2} ms", d.latency_ms));
                            }
                            ui.label(RichText::new(parts.join("   •   ")).color(TEXT_MUTED).size(11.5));

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let tgt = match &snap.decision {
                                    Some(d) if d.target_idx >= 0 => {
                                        format!("Target: [{}] {} ({:.1}s)", d.target_observer_slot, d.target_name, d.dwell_s)
                                    }
                                    _ => "Target: —".to_string(),
                                };
                                ui.label(RichText::new(tgt).color(ACCENT_GREEN).strong().size(12.0));
                            });
                        });
                    });

                ui.add_space(10.0);

                // Side-by-side CT / T 5-player boards
                let mut ct: Vec<&UiPlayer> = snap.players.iter().filter(|p| p.team == "CT").collect();
                let mut t: Vec<&UiPlayer> = snap.players.iter().filter(|p| p.team == "T").collect();
                let key_fn = |p: &&UiPlayer| {
                    (if p.observer_slot == 0 { 10 } else { p.observer_slot }, p.idx)
                };
                ct.sort_by_key(key_fn);
                t.sort_by_key(key_fn);

                let alive_pols: Vec<f32> = snap
                    .players
                    .iter()
                    .filter(|p| p.is_alive)
                    .filter_map(|p| p.policy)
                    .collect();
                let s_min = alive_pols.iter().copied().fold(f32::INFINITY, f32::min);
                let s_max = alive_pols.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let (s_min, s_max) = if s_min.is_finite() && s_max.is_finite() {
                    (s_min, s_max)
                } else {
                    (0.0, 1.0)
                };

                ui.columns(2, |cols| {
                    Frame::NONE
                        .fill(BG_CARD)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(9))
                        .inner_margin(Margin::same(10))
                        .show(&mut cols[0], |ui| {
                            ui.label(RichText::new("COUNTER-TERRORISTS (CT)").color(ACCENT_CT).strong().size(12.0));
                            ui.add_space(6.0);
                            for i in 0..5 {
                                Self::render_player_row(ui, ct.get(i).copied(), ACCENT_CT, s_min, s_max);
                                ui.add_space(5.0);
                            }
                        });

                    Frame::NONE
                        .fill(BG_CARD)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(9))
                        .inner_margin(Margin::same(10))
                        .show(&mut cols[1], |ui| {
                            ui.label(RichText::new("TERRORISTS (T)").color(ACCENT_T).strong().size(12.0));
                            ui.add_space(6.0);
                            for i in 0..5 {
                                Self::render_player_row(ui, t.get(i).copied(), ACCENT_T, s_min, s_max);
                                ui.add_space(5.0);
                            }
                        });
                });

                ui.add_space(10.0);

                // Live Switch & Event Log
                Frame::NONE
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.label(RichText::new("LIVE CAMERA & EVENT LOG").color(TEXT_MUTED).strong().size(11.0));
                        ui.add_space(4.0);
                        egui::ScrollArea::vertical()
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                for entry in snap.logs.iter().take(40) {
                                    ui.label(
                                        RichText::new(format!("[{}] {}", entry.time, entry.message))
                                            .font(FontId::monospace(11.0))
                                            .color(Color32::from_rgb(201, 209, 217)),
                                    );
                                }
                            });
                    });
            });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.controller.stop();
    }
}
