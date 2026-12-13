import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import App from "./App";

describe("Smart Vision Lab Studio App", () => {
  it("renders the workbench shell, header, and all 6 workspace nav items", () => {
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    render(
      <QueryClientProvider client={client}>
        <App />
      </QueryClientProvider>,
    );
    expect(screen.getByText("Smart Vision Lab")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Data" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Annotate" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Train" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Evaluate" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Compare" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Deploy" })).toBeTruthy();
  });
});
