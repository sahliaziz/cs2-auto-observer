//! Camera-switching backends: Netcon TCP (`spec_player "<name>"`), Windows SendInput, and Dry-Run.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use crate::win32::{get_cs2_process_status, send_scancode_keypress};

#[derive(Debug, Clone)]
pub struct SwitchResult {
    pub sent: bool,
    pub backend: String,
    pub detail: String,
}

pub enum SwitchBackend {
    DryRun,
    KeyPress {
        slot_keys: HashMap<String, String>,
        require_cs2_focus: bool,
        cooldown: Duration,
        last_sent_slot: i32,
        last_sent_ts: Option<Instant>,
    },
    Netcon {
        host: String,
        port: u16,
        cooldown: Duration,
        stream: Option<TcpStream>,
        connected: bool,
        last_error: String,
        last_sent_target: String,
        last_sent_ts: Option<Instant>,
    },
}

impl SwitchBackend {
    pub fn new_dryrun() -> Self {
        Self::DryRun
    }

    pub fn new_keypress(
        slot_keys: HashMap<String, String>,
        require_cs2_focus: bool,
        cooldown_ms: u64,
    ) -> Self {
        Self::KeyPress {
            slot_keys,
            require_cs2_focus,
            cooldown: Duration::from_millis(cooldown_ms.max(50)),
            last_sent_slot: -1,
            last_sent_ts: None,
        }
    }

    pub fn new_netcon(host: String, port: u16, cooldown_ms: u64) -> Self {
        Self::Netcon {
            host,
            port,
            cooldown: Duration::from_millis(cooldown_ms.max(50)),
            stream: None,
            connected: false,
            last_error: String::new(),
            last_sent_target: String::new(),
            last_sent_ts: None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::DryRun => "dryrun",
            Self::KeyPress { .. } => "keypress",
            Self::Netcon { .. } => "netcon",
        }
    }

    pub fn status_text(&self) -> String {
        match self {
            Self::DryRun => "Dry-Run Preview (no input sent)".to_string(),
            Self::KeyPress { require_cs2_focus, .. } => {
                if *require_cs2_focus {
                    "Key Presses (focus-guarded)".to_string()
                } else {
                    "Key Presses (unfocused allowed)".to_string()
                }
            }
            Self::Netcon { host, port, connected, .. } => {
                if *connected {
                    format!("Netcon connected ({host}:{port})")
                } else {
                    format!("Netcon waiting ({host}:{port})")
                }
            }
        }
    }

    pub fn switch_to(&mut self, observer_slot: i32, player_name: &str, force: bool) -> SwitchResult {
        match self {
            Self::DryRun => SwitchResult {
                sent: false,
                backend: "dryrun".to_string(),
                detail: format!("Dry-run: would observe [{observer_slot}] {player_name}"),
            },
            Self::KeyPress {
                slot_keys,
                require_cs2_focus,
                cooldown,
                last_sent_slot,
                last_sent_ts,
            } => {
                if !(0..=9).contains(&observer_slot) {
                    return SwitchResult {
                        sent: false,
                        backend: "keypress".to_string(),
                        detail: format!("Invalid observer_slot={observer_slot}"),
                    };
                }
                let now = Instant::now();
                if !force
                    && observer_slot == *last_sent_slot
                    && last_sent_ts.map(|t| now.duration_since(t) < *cooldown).unwrap_or(false)
                {
                    return SwitchResult {
                        sent: false,
                        backend: "keypress".to_string(),
                        detail: "Cooldown active".to_string(),
                    };
                }
                if *require_cs2_focus {
                    let proc = get_cs2_process_status();
                    if !proc.running {
                        return SwitchResult {
                            sent: false,
                            backend: "keypress".to_string(),
                            detail: "CS2 not running".to_string(),
                        };
                    }
                    if !proc.focused {
                        return SwitchResult {
                            sent: false,
                            backend: "keypress".to_string(),
                            detail: "Skipped (CS2 not focused)".to_string(),
                        };
                    }
                }
                let slot_str = observer_slot.to_string();
                let key = slot_keys.get(&slot_str).map(String::as_str).unwrap_or(&slot_str);
                if send_scancode_keypress(key) {
                    *last_sent_slot = observer_slot;
                    *last_sent_ts = Some(now);
                    SwitchResult {
                        sent: true,
                        backend: "keypress".to_string(),
                        detail: format!("Sent key '{key}' -> [{observer_slot}] {player_name}"),
                    }
                } else {
                    SwitchResult {
                        sent: false,
                        backend: "keypress".to_string(),
                        detail: format!("SendInput failed for '{key}'"),
                    }
                }
            }
            Self::Netcon {
                host,
                port,
                cooldown,
                stream,
                connected,
                last_error,
                last_sent_target,
                last_sent_ts,
            } => {
                let clean_name: String = player_name
                    .chars()
                    .filter(|&c| c >= ' ' && c != '"')
                    .collect::<String>()
                    .trim()
                    .to_string();
                let is_test = clean_name.starts_with("Test Slot ");
                let cmd = if !clean_name.is_empty() && !is_test {
                    format!("spec_player \"{clean_name}\"\r\n")
                } else if (0..=9).contains(&observer_slot) {
                    format!("spec_player {}\r\n", observer_slot + 1)
                } else {
                    return SwitchResult {
                        sent: false,
                        backend: "netcon".to_string(),
                        detail: "No valid player name or slot".to_string(),
                    };
                };

                let now = Instant::now();
                if !force
                    && cmd == *last_sent_target
                    && last_sent_ts.map(|t| now.duration_since(t) < *cooldown).unwrap_or(false)
                {
                    return SwitchResult {
                        sent: false,
                        backend: "netcon".to_string(),
                        detail: "Cooldown active".to_string(),
                    };
                }

                // Drain any pending console spam from existing TCP socket
                if let Some(s) = stream.as_mut() {
                    let _ = s.set_nonblocking(true);
                    let mut buf = [0u8; 4096];
                    let mut closed = false;
                    for _ in 0..32 {
                        match s.read(&mut buf) {
                            Ok(0) => {
                                closed = true;
                                break;
                            }
                            Ok(_) => continue,
                            Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                            Err(_) => {
                                closed = true;
                                break;
                            }
                        }
                    }
                    let _ = s.set_nonblocking(false);
                    if closed {
                        *stream = None;
                        *connected = false;
                    }
                }

                if stream.is_none() {
                    let addr_str = format!("{host}:{port}");
                    let parsed: Result<SocketAddr, _> = addr_str.parse();
                    let conn = match parsed {
                        Ok(sa) => TcpStream::connect_timeout(&sa, Duration::from_millis(350)),
                        Err(_) => TcpStream::connect(&addr_str),
                    };
                    match conn {
                        Ok(mut s) => {
                            let _ = s.set_write_timeout(Some(Duration::from_millis(350)));
                            let _ = s.set_read_timeout(Some(Duration::from_millis(350)));
                            let _ = s.write_all(b"spec_autodirector 0\r\n");
                            *stream = Some(s);
                            *connected = true;
                            last_error.clear();
                        }
                        Err(e) => {
                            *connected = false;
                            *last_error = e.to_string();
                            return SwitchResult {
                                sent: false,
                                backend: "netcon".to_string(),
                                detail: format!("Netcon {host}:{port} unreachable ({e})"),
                            };
                        }
                    }
                }

                if let Some(s) = stream.as_mut() {
                    match s.write_all(cmd.as_bytes()) {
                        Ok(()) => {
                            *last_sent_target = cmd.clone();
                            *last_sent_ts = Some(now);
                            SwitchResult {
                                sent: true,
                                backend: "netcon".to_string(),
                                detail: format!("Netcon `{}` -> {player_name}", cmd.trim()),
                            }
                        }
                        Err(e) => {
                            *stream = None;
                            *connected = false;
                            *last_error = e.to_string();
                            SwitchResult {
                                sent: false,
                                backend: "netcon".to_string(),
                                detail: format!("Netcon send error: {e}"),
                            }
                        }
                    }
                } else {
                    SwitchResult {
                        sent: false,
                        backend: "netcon".to_string(),
                        detail: "Netcon disconnected".to_string(),
                    }
                }
            }
        }
    }
}
