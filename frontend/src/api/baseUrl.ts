/**
 * Where the backend lives.
 *
 * The built browser SPA is served directly by FastAPI (same origin, so `""` resolves
 * `/api/*` and `ws(s)://host/ws/*` relative to `location.origin`), while `vite dev`
 * proxies `/api` and `/ws` to `127.0.0.1:8000` unless `VITE_API_BASE_URL` is set.
 */

export const DEFAULT_API_BASE_URL = "";

export interface BaseUrlSources {
  /** Build-time override for browser development against a remote backend. */
  env?: string | undefined;
}

function readSources(): BaseUrlSources {
  return {
    env: import.meta.env["VITE_API_BASE_URL"] as string | undefined,
  };
}

/** Resolve the backend base URL, without a trailing slash (`""` = same origin). */
export function resolveApiBaseUrl(sources: BaseUrlSources = readSources()): string {
  const env = sources.env;
  if (typeof env === "string" && env.trim() !== "") {
    return env.trim().replace(/\/+$/, "");
  }
  return DEFAULT_API_BASE_URL;
}

/** Turn a base URL (or current browser origin when empty) into a WebSocket URL for `path`. */
export function websocketUrl(path: string, baseUrl: string = resolveApiBaseUrl()): string {
  const effectiveBase =
    baseUrl !== ""
      ? baseUrl
      : typeof globalThis.location !== "undefined" && globalThis.location.origin
        ? globalThis.location.origin
        : "http://127.0.0.1:8000";
  const url = new URL(path, `${effectiveBase}/`);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.toString();
}
