use std::fs::File;
use std::io::Read;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};
use tauri::{Manager, RunEvent};
use tauri_plugin_shell::process::CommandChild;
use tauri_plugin_shell::ShellExt;

const SIDECAR_HEALTH_URL: &str = "http://127.0.0.1:8765/api/health";
const SIDECAR_HOST: &str = "127.0.0.1";
const SIDECAR_PORT: &str = "8765";

/// Managed state tracking the FastAPI Python sidecar process group (`pgid`) and handles.
pub struct SidecarState {
    pub dev_child: Mutex<Option<Child>>,
    pub sidecar_child: Mutex<Option<CommandChild>>,
    pub pgid: Mutex<Option<i32>>,
}

impl Default for SidecarState {
    fn default() -> Self {
        Self {
            dev_child: Mutex::new(None),
            sidecar_child: Mutex::new(None),
            pgid: Mutex::new(None),
        }
    }
}

impl SidecarState {
    /// Terminate the entire Python sidecar process group via `SIGTERM` (`killpg`).
    pub fn terminate_process_group(&self) {
        if let Ok(mut pgid_guard) = self.pgid.lock() {
            if let Some(pgid) = pgid_guard.take() {
                unsafe {
                    libc::killpg(pgid, libc::SIGTERM);
                }
            }
        }
        if let Ok(mut child_guard) = self.dev_child.lock() {
            if let Some(mut child) = child_guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
        if let Ok(mut sc_guard) = self.sidecar_child.lock() {
            if let Some(sc) = sc_guard.take() {
                let _ = sc.kill();
            }
        }
    }
}

/// Poll `GET http://127.0.0.1:8765/api/health` until `200 OK` or timeout.
fn wait_for_sidecar_health(timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(resp) = ureq::get(SIDECAR_HEALTH_URL)
            .timeout(Duration::from_millis(400))
            .call()
        {
            if resp.status() == 200 {
                return Ok(());
            }
        }
        thread::sleep(Duration::from_millis(120));
    }
    Err(format!(
        "Timed out waiting for Polecat FastAPI sidecar health check at {}",
        SIDECAR_HEALTH_URL
    ))
}

fn spawn_polecat_sidecar(app: &tauri::AppHandle, state: &SidecarState) -> Result<(), String> {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".."));

    let venv_uvicorn = repo_root.join(".venv/bin/uvicorn");
    let alt_venv_uvicorn = repo_root.join("venv/bin/uvicorn");
    let uvicorn_bin = if venv_uvicorn.is_file() {
        Some(venv_uvicorn)
    } else if alt_venv_uvicorn.is_file() {
        Some(alt_venv_uvicorn)
    } else {
        None
    };

    if cfg!(debug_assertions) || uvicorn_bin.is_some() {
        let bin = uvicorn_bin.unwrap_or_else(|| PathBuf::from("../.venv/bin/uvicorn"));
        let mut cmd = Command::new(bin);
        cmd.current_dir(&repo_root)
            .args([
                "polecat_rt.api.server:app",
                "--host",
                SIDECAR_HOST,
                "--port",
                SIDECAR_PORT,
            ])
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .process_group(0); // Spawn in dedicated process group for clean killpg(SIGTERM)

        let child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn uvicorn sidecar: {e}"))?;
        let pid = child.id() as i32;
        if let Ok(mut pgid_guard) = state.pgid.lock() {
            *pgid_guard = Some(pid);
        }
        if let Ok(mut child_guard) = state.dev_child.lock() {
            *child_guard = Some(child);
        }
    } else {
        let sidecar_cmd = app
            .shell()
            .sidecar("polecat-server")
            .map_err(|e| format!("Failed to configure polecat-server sidecar: {e}"))?
            .args(["--host", SIDECAR_HOST, "--port", SIDECAR_PORT]);
        let (_rx, child) = sidecar_cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn polecat-server sidecar binary: {e}"))?;
        let pid = child.pid() as i32;
        if let Ok(mut pgid_guard) = state.pgid.lock() {
            *pgid_guard = Some(pid);
        }
        if let Ok(mut sc_guard) = state.sidecar_child.lock() {
            *sc_guard = Some(child);
        }
    }

    wait_for_sidecar_health(Duration::from_secs(15))
}

fn call_sidecar_bytes(url: &str, method: &str, timeout_secs: u64) -> Result<Vec<u8>, String> {
    let req = if method.eq_ignore_ascii_case("POST") {
        ureq::post(url)
    } else {
        ureq::get(url)
    }
    .timeout(Duration::from_secs(timeout_secs));

    let resp = match req.call() {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => {
            let body = r.into_string().unwrap_or_default();
            return Err(format!("Backend HTTP {code}: {body}"));
        }
        Err(e) => {
            return Err(format!("Sidecar request failed: {e}"));
        }
    };

    let mut bytes: Vec<u8> = Vec::new();
    resp.into_reader()
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Failed reading artifact bytes: {e}"))?;
    Ok(bytes)
}

fn resolve_export_path(dest_path: Option<String>, default_filename: &str) -> Result<PathBuf, String> {
    if let Some(chosen_file) = dest_path {
        let p = PathBuf::from(chosen_file);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed creating export directory: {e}"))?;
            }
        }
        Ok(p)
    } else {
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .map(PathBuf::from);
        let target_dir = repo_root
            .map(|r| r.join("outputs").join("exports"))
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Downloads")))
            .unwrap_or_else(|| PathBuf::from("/tmp"));
        std::fs::create_dir_all(&target_dir)
            .map_err(|e| format!("Failed creating export directory: {e}"))?;
        let safe_name = PathBuf::from(default_filename)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "polecat_export.bin".to_string());
        Ok(target_dir.join(safe_name))
    }
}

#[tauri::command]
fn export_manufacturing_pack(
    run_id: String,
    dest_path: Option<String>,
    dest_dir: Option<String>,
) -> Result<String, String> {
    if run_id.contains("..") || run_id.contains('/') {
        return Err("Invalid run_id".to_string());
    }
    let url = format!(
        "http://{}:{}/api/artifacts/{}/export-pack",
        SIDECAR_HOST, SIDECAR_PORT, run_id
    );
    let bytes = call_sidecar_bytes(&url, "POST", 180)?;

    let out_path = if dest_path.is_some() {
        resolve_export_path(dest_path, &format!("polecat_{run_id}_manufacturing_pack.zip"))?
    } else if let Some(dir_str) = dest_dir {
        let target_dir = PathBuf::from(dir_str);
        std::fs::create_dir_all(&target_dir)
            .map_err(|e| format!("Failed creating export directory: {e}"))?;
        target_dir.join(format!("polecat_{}_manufacturing_pack.zip", run_id))
    } else {
        resolve_export_path(None, &format!("polecat_{run_id}_manufacturing_pack.zip"))?
    };

    let mut file =
        File::create(&out_path).map_err(|e| format!("Failed creating zip file: {e}"))?;
    std::io::Write::write_all(&mut file, &bytes)
        .map_err(|e| format!("Failed writing zip file: {e}"))?;

    Ok(out_path.to_string_lossy().into_owned())
}

#[tauri::command]
fn save_artifact_from_url(
    url: String,
    method: Option<String>,
    dest_path: Option<String>,
    default_filename: String,
) -> Result<String, String> {
    let prefix = format!("http://{}:{}/", SIDECAR_HOST, SIDECAR_PORT);
    if !url.starts_with(&prefix) || url.contains("..") {
        return Err(format!("Refusing unsafe artifact URL: {url}"));
    }
    let http_method = method.unwrap_or_else(|| "GET".to_string());
    let bytes = call_sidecar_bytes(&url, &http_method, 180)?;
    let out_path = resolve_export_path(dest_path, &default_filename)?;
    let mut file =
        File::create(&out_path).map_err(|e| format!("Failed creating export file: {e}"))?;
    std::io::Write::write_all(&mut file, &bytes)
        .map_err(|e| format!("Failed writing export file: {e}"))?;
    Ok(out_path.to_string_lossy().into_owned())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .manage(SidecarState::default())
        .invoke_handler(tauri::generate_handler![
            export_manufacturing_pack,
            save_artifact_from_url
        ])
        .setup(|app| {
            let handle = app.handle().clone();
            let state = app.state::<SidecarState>();
            spawn_polecat_sidecar(&handle, &state)?;
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Polecat Works Tauri v2 application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
            let state = app_handle.state::<SidecarState>();
            state.terminate_process_group();
        }
    });
}
