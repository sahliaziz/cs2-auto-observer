//! Native Windows utilities: CS2 process/focus detection, Steam/GSI/binds installer,
//! AZERTY keyboard detection, hardware SendInput, and global Ctrl+Shift+F9 hotkey.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

pub const GSI_CFG_FILENAME: &str = "gamestate_integration_auto_observer.cfg";
pub const OBSERVER_BINDS_FILENAME: &str = "auto_observer.cfg";

#[derive(Debug, Clone, Default)]
pub struct Cs2ProcessStatus {
    pub running: bool,
    pub focused: bool,
    pub pid: Option<u32>,
    pub exe_path: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct GsiInstallStatus {
    pub cs2_cfg_dir: Option<String>,
    pub cfg_file: Option<String>,
    pub installed: bool,
    pub up_to_date: bool,
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::OsString;
    use std::mem::{size_of, zeroed};
    use std::os::windows::ffi::OsStringExt;

    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, MAX_PATH};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };
    use windows_sys::Win32::System::Registry::{
        RegCloseKey, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE,
        KEY_READ,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentThreadId, OpenProcess, QueryFullProcessImageNameW,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyboardLayout, MapVirtualKeyExW, RegisterHotKey, SendInput, UnregisterHotKey, INPUT,
        INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE, MOD_CONTROL,
        MOD_NOREPEAT, MOD_SHIFT, VK_F9,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetMessageW, GetWindowThreadProcessId, PostThreadMessageW, MSG,
        WM_HOTKEY, WM_QUIT,
    };

    fn wide_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        OsString::from_wide(&buf[..len]).to_string_lossy().to_string()
    }

    fn str_to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn query_exe_path(pid: u32) -> Option<String> {
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return None;
            }
            let mut buf = [0u16; 1024];
            let mut len = buf.len() as u32;
            let ok = QueryFullProcessImageNameW(h, 0, buf.as_mut_ptr(), &mut len);
            CloseHandle(h);
            if ok != 0 && len > 0 {
                Some(OsString::from_wide(&buf[..len as usize]).to_string_lossy().to_string())
            } else {
                None
            }
        }
    }

    pub fn get_cs2_process_status() -> Cs2ProcessStatus {
        let mut pids: Vec<u32> = Vec::new();
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap != INVALID_HANDLE_VALUE && !snap.is_null() {
                let mut entry: PROCESSENTRY32W = zeroed();
                entry.dwSize = size_of::<PROCESSENTRY32W>() as u32;
                if Process32FirstW(snap, &mut entry) != 0 {
                    loop {
                        let name = wide_to_string(&entry.szExeFile);
                        if name.eq_ignore_ascii_case("cs2.exe") {
                            pids.push(entry.th32ProcessID);
                        }
                        if Process32NextW(snap, &mut entry) == 0 {
                            break;
                        }
                    }
                }
                CloseHandle(snap);
            }
        }
        if pids.is_empty() {
            return Cs2ProcessStatus::default();
        }
        let fg_pid = unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_null() {
                0u32
            } else {
                let mut pid = 0u32;
                GetWindowThreadProcessId(hwnd, &mut pid);
                pid
            }
        };
        let pid = pids[0];
        Cs2ProcessStatus {
            running: true,
            focused: fg_pid != 0 && pids.contains(&fg_pid),
            pid: Some(pid),
            exe_path: query_exe_path(pid),
        }
    }

    fn read_reg_sz(hive: HKEY, subkey: &str, value_name: &str) -> Option<String> {
        unsafe {
            let mut hkey: HKEY = std::ptr::null_mut();
            let sub_w = str_to_wide(subkey);
            if RegOpenKeyExW(hive, sub_w.as_ptr(), 0, KEY_READ, &mut hkey) != 0 {
                return None;
            }
            let val_w = str_to_wide(value_name);
            let mut buf = [0u16; MAX_PATH as usize * 2];
            let mut byte_len = (buf.len() * 2) as u32;
            let rc = RegQueryValueExW(
                hkey,
                val_w.as_ptr(),
                std::ptr::null(),
                std::ptr::null_mut(),
                buf.as_mut_ptr() as *mut u8,
                &mut byte_len,
            );
            RegCloseKey(hkey);
            if rc == 0 && byte_len >= 2 {
                let s = wide_to_string(&buf[..(byte_len as usize / 2)]);
                if !s.trim().is_empty() {
                    return Some(s.trim().to_string());
                }
            }
            None
        }
    }

    pub fn steam_registry_roots() -> Vec<PathBuf> {
        let mut out = Vec::new();
        for (hive, sub, val) in [
            (HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
            (HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
            (HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath"),
        ] {
            if let Some(s) = read_reg_sz(hive, sub, val) {
                let p = PathBuf::from(s);
                if p.is_dir() && !out.contains(&p) {
                    out.push(p);
                }
            }
        }
        out
    }

    pub fn is_azerty_keyboard_layout() -> bool {
        unsafe {
            let hkl = GetKeyboardLayout(0);
            let vk = MapVirtualKeyExW(0x02, 3, hkl);
            let ch = MapVirtualKeyExW(vk, 2, hkl) & 0xFFFF;
            if ch == ('&' as u32) {
                return true;
            }
            let lang = (hkl as usize) & 0xFFFF;
            matches!(lang, 0x040C | 0x080C | 0x0813)
        }
    }

    pub fn send_scancode_raw(scancode: u16, hold_ms: u64) -> bool {
        unsafe {
            let down = INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: 0,
                        wScan: scancode,
                        dwFlags: KEYEVENTF_SCANCODE,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            };
            let up = INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: 0,
                        wScan: scancode,
                        dwFlags: KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            };
            let s1 = SendInput(1, &down, size_of::<INPUT>() as i32);
            if hold_ms > 0 {
                thread::sleep(Duration::from_millis(hold_ms));
            }
            let s2 = SendInput(1, &up, size_of::<INPUT>() as i32);
            s1 == 1 && s2 == 1
        }
    }

    pub struct GlobalHotkeyHandle {
        stop: Arc<AtomicBool>,
        tid: Arc<AtomicU32>,
        pub registered: Arc<AtomicBool>,
    }

    impl GlobalHotkeyHandle {
        pub fn start<F: Fn() + Send + 'static>(on_trigger: F) -> Self {
            let stop = Arc::new(AtomicBool::new(false));
            let tid = Arc::new(AtomicU32::new(0));
            let registered = Arc::new(AtomicBool::new(false));

            let stop_c = stop.clone();
            let tid_c = tid.clone();
            let reg_c = registered.clone();

            thread::spawn(move || unsafe {
                const HOTKEY_ID: i32 = 0xA0B5;
                tid_c.store(GetCurrentThreadId(), Ordering::SeqCst);
                let mods = MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT;
                let ok = RegisterHotKey(std::ptr::null_mut(), HOTKEY_ID, mods, VK_F9 as u32) != 0;
                reg_c.store(ok, Ordering::SeqCst);
                if !ok {
                    return;
                }
                let mut msg: MSG = zeroed();
                while !stop_c.load(Ordering::SeqCst) {
                    let ret = GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0);
                    if ret <= 0 {
                        break;
                    }
                    if msg.message == WM_HOTKEY && msg.wParam == (HOTKEY_ID as usize) {
                        on_trigger();
                    }
                }
                UnregisterHotKey(std::ptr::null_mut(), HOTKEY_ID);
                reg_c.store(false, Ordering::SeqCst);
            });

            Self { stop, tid, registered }
        }

        pub fn stop(&self) {
            self.stop.store(true, Ordering::SeqCst);
            let t = self.tid.load(Ordering::SeqCst);
            if t != 0 {
                unsafe {
                    PostThreadMessageW(t, WM_QUIT, 0, 0);
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;
    pub fn get_cs2_process_status() -> Cs2ProcessStatus { Cs2ProcessStatus::default() }
    pub fn steam_registry_roots() -> Vec<PathBuf> { Vec::new() }
    pub fn is_azerty_keyboard_layout() -> bool { false }
    pub fn send_scancode_raw(_scancode: u16, _hold_ms: u64) -> bool { false }
    pub struct GlobalHotkeyHandle { pub registered: Arc<AtomicBool> }
    impl GlobalHotkeyHandle {
        pub fn start<F: Fn() + Send + 'static>(_f: F) -> Self { Self { registered: Arc::new(AtomicBool::new(false)) } }
        pub fn stop(&self) {}
    }
}

pub use imp::{get_cs2_process_status, is_azerty_keyboard_layout, GlobalHotkeyHandle};

pub fn key_name_to_scancode(key: &str) -> Option<u16> {
    match key.to_lowercase().trim() {
        "1" => Some(0x02),
        "2" => Some(0x03),
        "3" => Some(0x04),
        "4" => Some(0x05),
        "5" => Some(0x06),
        "6" => Some(0x07),
        "7" => Some(0x08),
        "8" => Some(0x09),
        "9" => Some(0x0A),
        "0" => Some(0x0B),
        "f1" => Some(0x3B),
        "f2" => Some(0x3C),
        "f3" => Some(0x3D),
        "f4" => Some(0x3E),
        "f5" => Some(0x3F),
        "f6" => Some(0x40),
        "f7" => Some(0x41),
        "f8" => Some(0x42),
        "f9" => Some(0x43),
        "f10" => Some(0x44),
        "num1" => Some(0x4F),
        "num2" => Some(0x50),
        "num3" => Some(0x51),
        "num4" => Some(0x4B),
        "num5" => Some(0x4C),
        "num6" => Some(0x4D),
        "num7" => Some(0x47),
        "num8" => Some(0x48),
        "num9" => Some(0x49),
        "num0" => Some(0x52),
        _ => None,
    }
}

pub fn send_scancode_keypress(key_name: &str) -> bool {
    if let Some(sc) = key_name_to_scancode(key_name) {
        imp::send_scancode_raw(sc, 45)
    } else {
        false
    }
}

pub fn parse_steam_library_folders(vdf: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for line in vdf.lines() {
        let lower = line.to_lowercase();
        if let Some(pos) = lower.find("\"path\"") {
            let rest = &line[pos + 6..];
            if let Some(first_q) = rest.find('"') {
                let after = &rest[first_q + 1..];
                if let Some(end_q) = after.find('"') {
                    let raw = after[..end_q].replace("\\\\", "\\");
                    let p = PathBuf::from(raw);
                    if !out.contains(&p) {
                        out.push(p);
                    }
                }
            }
        }
    }
    out
}

pub fn find_cs2_cfg_dir(override_dir: Option<&str>, cs2_exe: Option<&str>) -> Option<PathBuf> {
    if let Some(ov) = override_dir {
        if !ov.trim().is_empty() {
            let p = PathBuf::from(ov.trim());
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    if let Some(exe) = cs2_exe {
        let p = Path::new(exe);
        if let Some(game_dir) = p.parent().and_then(|d| d.parent()).and_then(|d| d.parent()) {
            let cand = game_dir.join("csgo").join("cfg");
            if cand.is_dir() {
                return Some(cand);
            }
        }
    }

    let mut steam_roots = imp::steam_registry_roots();
    for fb in [
        r"C:\Program Files (x86)\Steam",
        r"C:\Program Files\Steam",
        r"D:\Steam",
        r"D:\SteamLibrary",
        r"E:\SteamLibrary",
    ] {
        let p = PathBuf::from(fb);
        if p.is_dir() && !steam_roots.contains(&p) {
            steam_roots.push(p);
        }
    }

    let mut libs = steam_roots.clone();
    for sr in &steam_roots {
        for rel in ["steamapps/libraryfolders.vdf", "config/libraryfolders.vdf"] {
            if let Ok(txt) = fs::read_to_string(sr.join(rel)) {
                for lib in parse_steam_library_folders(&txt) {
                    if !libs.contains(&lib) {
                        libs.push(lib);
                    }
                }
            }
        }
    }

    for lib in libs {
        let cand = lib
            .join("steamapps")
            .join("common")
            .join("Counter-Strike Global Offensive")
            .join("game")
            .join("csgo")
            .join("cfg");
        if cand.is_dir() {
            return Some(cand);
        }
    }
    None
}

pub fn generate_gsi_config_text(host: &str, port: u16, token: &str) -> String {
    format!(
        "\"CS2 Auto-Observer Live Client\"\n\
{{\n\
    \"uri\"                         \"http://{host}:{port}/gsi\"\n\
    \"timeout\"                     \"5.0\"\n\
    \"buffer\"                      \"0.05\"\n\
    \"throttle\"                    \"0.10\"\n\
    \"heartbeat\"                   \"1.0\"\n\
    \"auth\"\n\
    {{\n\
        \"token\"                   \"{token}\"\n\
    }}\n\
    \"data\"\n\
    {{\n\
        \"provider\"                \"1\"\n\
        \"map\"                     \"1\"\n\
        \"round\"                   \"1\"\n\
        \"player_id\"               \"1\"\n\
        \"player_state\"            \"1\"\n\
        \"player_weapons\"          \"1\"\n\
        \"player_match_stats\"      \"1\"\n\
        \"player_position\"         \"1\"\n\
        \"allplayers_id\"           \"1\"\n\
        \"allplayers_state\"        \"1\"\n\
        \"allplayers_match_stats\"  \"1\"\n\
        \"allplayers_weapons\"      \"1\"\n\
        \"allplayers_position\"     \"1\"\n\
        \"allgrenades\"             \"1\"\n\
        \"bomb\"                    \"1\"\n\
        \"phase_countdowns\"        \"1\"\n\
    }}\n\
}}\n"
    )
}

pub fn get_gsi_install_status(
    host: &str,
    port: u16,
    token: &str,
    cfg_dir_override: Option<&str>,
    cs2_exe: Option<&str>,
) -> GsiInstallStatus {
    let Some(cfg_dir) = find_cs2_cfg_dir(cfg_dir_override, cs2_exe) else {
        return GsiInstallStatus::default();
    };
    let cfg_file = cfg_dir.join(GSI_CFG_FILENAME);
    let expected = generate_gsi_config_text(host, port, token);
    let installed = cfg_file.is_file();
    let up_to_date = installed
        && fs::read_to_string(&cfg_file)
            .map(|c| c.trim() == expected.trim())
            .unwrap_or(false);
    GsiInstallStatus {
        cs2_cfg_dir: Some(cfg_dir.to_string_lossy().to_string()),
        cfg_file: Some(cfg_file.to_string_lossy().to_string()),
        installed,
        up_to_date,
    }
}

pub fn install_gsi_config(
    host: &str,
    port: u16,
    token: &str,
    cfg_dir_override: Option<&str>,
    cs2_exe: Option<&str>,
) -> Result<(PathBuf, bool), String> {
    let cfg_dir = find_cs2_cfg_dir(cfg_dir_override, cs2_exe)
        .ok_or_else(|| "Could not locate CS2 game\\csgo\\cfg folder automatically.".to_string())?;
    let cfg_file = cfg_dir.join(GSI_CFG_FILENAME);
    fs::write(&cfg_file, generate_gsi_config_text(host, port, token))
        .map_err(|e| format!("Failed to write {}: {e}", cfg_file.display()))?;
    let restart_rec = get_cs2_process_status().running;
    Ok((cfg_file, restart_rec))
}

pub fn generate_observer_binds_text(preset: &str) -> String {
    match preset {
        "numpad" => {
            let mut lines = vec![
                "// CS2 Auto-Observer Numpad spectator binds (AZERTY & QWERTY safe)".to_string(),
                "spec_autodirector 0".to_string(),
                "bind \"KP_0\" \"spec_player 1\"".to_string(),
            ];
            for i in 1..=9 {
                lines.push(format!("bind \"KP_{i}\" \"spec_player {}\"", i + 1));
            }
            lines.push("echo \"[Auto-Observer] Numpad KP_0..KP_9 binds loaded\"".to_string());
            lines.join("\n") + "\n"
        }
        "toprow" => {
            let mut lines = vec![
                "// CS2 Auto-Observer Top-Row spectator binds (physical scancodes)".to_string(),
                "spec_autodirector 0".to_string(),
                "spec_usenumberkeys_nobinds 0".to_string(),
            ];
            for i in 1..=10 {
                lines.push(format!("bind \"scancode{}\" \"slot{i}\"", 29 + i));
            }
            lines.push("echo \"[Auto-Observer] Top-Row scancode binds loaded\"".to_string());
            lines.join("\n") + "\n"
        }
        _ => {
            let mut lines = vec![
                "// CS2 Auto-Observer F1..F10 spectator binds (AZERTY & QWERTY safe)".to_string(),
                "spec_autodirector 0".to_string(),
            ];
            for i in 1..=9 {
                lines.push(format!("bind \"F{i}\" \"spec_player {}\"", i + 1));
            }
            lines.push("bind \"F10\" \"spec_player 1\"".to_string());
            lines.push("echo \"[Auto-Observer] F1..F10 binds loaded\"".to_string());
            lines.join("\n") + "\n"
        }
    }
}

pub fn install_observer_binds(
    preset: &str,
    cfg_dir_override: Option<&str>,
    cs2_exe: Option<&str>,
) -> Result<PathBuf, String> {
    let cfg_dir = find_cs2_cfg_dir(cfg_dir_override, cs2_exe)
        .ok_or_else(|| "Could not locate CS2 game\\csgo\\cfg folder automatically.".to_string())?;
    let binds_file = cfg_dir.join(OBSERVER_BINDS_FILENAME);
    fs::write(&binds_file, generate_observer_binds_text(preset))
        .map_err(|e| format!("Failed to write {}: {e}", binds_file.display()))?;
    Ok(binds_file)
}
