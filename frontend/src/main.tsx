import { shouldRetry } from "./api/retry";

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { initTheme } from "@vitavision/ui";

import App from "./App";
import { CrashBoundary, installCrashHandlers } from "./components/CrashScreen";
import "./styles.css";
import { THEME_STORAGE_KEY } from "./themeStorageKey";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: shouldRetry,
      staleTime: 10_000,
    },
  },
});

const container = document.getElementById("root");
if (container === null) {
  throw new Error("index.html is missing its #root element.");
}

installCrashHandlers(container);
initTheme(THEME_STORAGE_KEY);

createRoot(container).render(
  <StrictMode>
    <CrashBoundary>
      <QueryClientProvider client={queryClient}>
        <App />
      </QueryClientProvider>
    </CrashBoundary>
  </StrictMode>,
);
