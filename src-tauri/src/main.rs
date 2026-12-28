#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::TcpListener;
use std::process::{Child, Command};
use std::sync::Mutex;

use rand::distributions::Alphanumeric;
use rand::{thread_rng, Rng};
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Manager, WindowEvent};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut};

struct SidecarState {
    child: Mutex<Option<Child>>,
}

fn find_free_loopback_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
        .unwrap_or(8765)
}

fn generate_session_token() -> String {
    thread_rng()
        .sample_iter(&Alphanumeric)
        .take(32)
        .map(char::from)
        .collect()
}

fn spawn_python_engine(port: u16, token: &str) -> Option<Child> {
    let py = std::env::var("LOOM_PYTHON_BIN").unwrap_or_else(|_| {
        if cfg!(target_os = "windows") {
            "..\\.venv\\Scripts\\python.exe".to_string()
        } else {
            "../.venv/bin/python".to_string()
        }
    });

    Command::new(py)
        .args(["-m", "backend.main", "--host", "127.0.0.1", "--port", &port.to_string()])
        .env("LOCAL_KG_API_TOKEN", token)
        .current_dir("..")
        .spawn()
        .ok()
}

fn toggle_main_window(app: &tauri::AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        if win.is_visible().unwrap_or(false) {
            let _ = win.hide();
        } else {
            let _ = win.show();
            let _ = win.set_focus();
        }
    }
}

fn main() {
    let port = find_free_loopback_port();
    let token = generate_session_token();
    let child = spawn_python_engine(port, &token);

    let init_script = format!(
        "window.__LOCAL_KG_CONFIG__ = {{ baseUrl: 'http://127.0.0.1:{}', token: '{}' }};",
        port, token
    );

    tauri::Builder::default()
        .manage(SidecarState {
            child: Mutex::new(child),
        })
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .setup(move |app| {
            // Inject dynamic loopback port & session token into the WebView
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.eval(&init_script);
            }

            // System tray menu (Show / Quit)
            let show_item = MenuItem::with_id(app, "show", "打开 LoomLocal 检索窗", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "退出（并停止本地引擎）", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show_item, &quit_item])?;

            let _tray = TrayIconBuilder::new()
                .menu(&menu)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => toggle_main_window(app),
                    "quit" => {
                        if let Some(state) = app.try_state::<SidecarState>() {
                            if let Ok(mut guard) = state.child.lock() {
                                if let Some(mut c) = guard.take() {
                                    let _ = c.kill();
                                }
                            }
                        }
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        toggle_main_window(tray.app_handle());
                    }
                })
                .build(app)?;

            // Global shortcut: Cmd+Shift+K on macOS, Alt+Space on Windows/Linux
            let shortcut = if cfg!(target_os = "macos") {
                Shortcut::new(Some(Modifiers::SUPER | Modifiers::SHIFT), Code::KeyK)
            } else {
                Shortcut::new(Some(Modifiers::ALT), Code::Space)
            };
            let handle = app.handle().clone();
            let _ = app.global_shortcut().on_shortcut(shortcut, move |_app, _sc, _ev| {
                toggle_main_window(&handle);
            });

            Ok(())
        })
        .on_window_event(|window, event| {
            // Close button hides to system tray instead of killing the background watcher
            if let WindowEvent::CloseRequested { api, .. } = event {
                let _ = window.hide();
                api.prevent_close();
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running LoomLocal Tauri application");
}
