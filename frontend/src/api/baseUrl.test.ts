import { describe, expect, it } from "vitest";

import { DEFAULT_API_BASE_URL, resolveApiBaseUrl, websocketUrl } from "./baseUrl";

describe("resolveApiBaseUrl", () => {
  it("uses build-time environment override when set", () => {
    expect(resolveApiBaseUrl({ env: "http://localhost:9000/" })).toBe("http://localhost:9000");
  });

  it("defaults to same-origin empty string for FastAPI-served SPA & Vite proxy", () => {
    expect(resolveApiBaseUrl({})).toBe(DEFAULT_API_BASE_URL);
    expect(resolveApiBaseUrl({ env: "   " })).toBe("");
  });
});

describe("websocketUrl", () => {
  it("swaps http for ws", () => {
    expect(websocketUrl("/ws/echo", "http://127.0.0.1:8000")).toBe("ws://127.0.0.1:8000/ws/echo");
  });

  it("swaps https for wss", () => {
    expect(websocketUrl("/ws/echo", "https://example.test")).toBe("wss://example.test/ws/echo");
  });
});
