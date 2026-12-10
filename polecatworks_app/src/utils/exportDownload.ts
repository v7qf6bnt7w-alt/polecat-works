import { invoke } from "@tauri-apps/api/core";
import { save } from "@tauri-apps/plugin-dialog";

export interface SaveArtifactOptions {
  apiBase: string;
  urlPath: string;
  defaultFilename: string;
  dialogTitle?: string;
  filterName?: string;
  extensions?: string[];
  method?: "GET" | "POST";
  onLog?: (msg: string) => void;
  onToast?: (toast: { kind: "ok" | "error"; message: string; path?: string }) => void;
}

export async function extractHttpError(resp: Response): Promise<string> {
  const statusPrefix = `HTTP ${resp.status}`;
  try {
    const text = await resp.text();
    if (!text) return statusPrefix;
    try {
      const parsed = JSON.parse(text) as { detail?: unknown; error?: unknown };
      if (typeof parsed.detail === "string" && parsed.detail.length > 0) {
        return `${statusPrefix}: ${parsed.detail}`;
      }
      if (typeof parsed.error === "string" && parsed.error.length > 0) {
        return `${statusPrefix}: ${parsed.error}`;
      }
    } catch {
      // Plain text error body
    }
    return `${statusPrefix}: ${text.slice(0, 280)}`;
  } catch {
    return statusPrefix;
  }
}

export async function saveBackendArtifact(opts: SaveArtifactOptions): Promise<string | null> {
  const fullUrl = opts.urlPath.startsWith("http")
    ? opts.urlPath
    : `${opts.apiBase}${opts.urlPath}`;
  const method = opts.method ?? "GET";
  const exts = opts.extensions ?? ["zip"];

  try {
    if ("__TAURI_INTERNALS__" in window) {
      let chosenPath: string | null = null;
      try {
        chosenPath = await save({
          title: opts.dialogTitle ?? `Save ${opts.defaultFilename}`,
          defaultPath: opts.defaultFilename,
          filters: [{ name: opts.filterName ?? "Export File", extensions: exts }],
        });
      } catch {
        // Fallback directly to outputs/exports if native portal dialog is cancelled or unavailable
        chosenPath = null;
      }

      if (chosenPath === null) {
        const savedPath = await invoke<string>("save_artifact_from_url", {
          url: fullUrl,
          method,
          destPath: null,
          defaultFilename: opts.defaultFilename,
        });
        opts.onLog?.(`[Export] Saved directly to ${savedPath}`);
        opts.onToast?.({ kind: "ok", message: `Saved ${opts.defaultFilename}`, path: savedPath });
        return savedPath;
      }

      const savedPath = await invoke<string>("save_artifact_from_url", {
        url: fullUrl,
        method,
        destPath: chosenPath,
        defaultFilename: opts.defaultFilename,
      });
      opts.onLog?.(`[Export] Saved to ${savedPath}`);
      opts.onToast?.({ kind: "ok", message: `Saved ${opts.defaultFilename}`, path: savedPath });
      return savedPath;
    }

    // Browser dev mode: persist in outputs/exports AND trigger browser download
    const resp = await fetch(fullUrl, { method });
    if (!resp.ok) {
      throw new Error(await extractHttpError(resp));
    }
    const blob = await resp.blob();
    const blobUrl = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = blobUrl;
    link.download = opts.defaultFilename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(blobUrl);

    let mirrorPath = opts.defaultFilename;
    try {
      const mirrorResp = await fetch(`${opts.apiBase}/api/export/save-local`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          artifact_url: opts.urlPath,
          filename: opts.defaultFilename,
        }),
      });
      if (mirrorResp.ok) {
        const m = (await mirrorResp.json()) as { saved_path?: string };
        if (m.saved_path) mirrorPath = m.saved_path;
      }
    } catch {
      // Mirror optional in standalone browser session
    }
    opts.onLog?.(`[Export] Saved ${opts.defaultFilename} (${mirrorPath})`);
    opts.onToast?.({ kind: "ok", message: `Saved ${opts.defaultFilename}`, path: mirrorPath });
    return mirrorPath;
  } catch (err) {
    const errMsg = err instanceof Error ? err.message : String(err);
    opts.onLog?.(`[ERROR] Export ${opts.defaultFilename} failed: ${errMsg}`);
    opts.onToast?.({ kind: "error", message: `Export failed: ${errMsg}` });
    return null;
  }
}
