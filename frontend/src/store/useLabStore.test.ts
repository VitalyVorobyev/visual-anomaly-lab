import { describe, expect, it } from "vitest";

import { readStateFromSearch, writeSearchFromState, type LabSelectionState } from "./useLabStore";

describe("useLabStore URL codec", () => {
  it("defaults to data workspace when query string is empty", () => {
    const parsed = readStateFromSearch("");
    expect(parsed.ws).toBe("data");
    expect(parsed.datasetId).toBeNull();
    expect(parsed.compareIds).toEqual([]);
  });

  it("round-trips workspace, dataset, run, sample, image, and compare ids", () => {
    const state: LabSelectionState = {
      ws: "compare",
      datasetId: 3,
      experimentId: 12,
      sampleId: 44,
      imageId: 88,
      compareIds: [10, 12, 14],
      taskFilter: "object_detection",
      importDrawerOpen: false,
    };
    const qs = writeSearchFromState(state);
    const back = readStateFromSearch(qs);
    expect(back.ws).toBe("compare");
    expect(back.datasetId).toBe(3);
    expect(back.experimentId).toBe(12);
    expect(back.sampleId).toBe(44);
    expect(back.imageId).toBe(88);
    expect(back.compareIds).toEqual([10, 12, 14]);
    expect(back.taskFilter).toBe("object_detection");
  });

  it("ignores unknown workspace values and duplicates in compare list", () => {
    const parsed = readStateFromSearch("?ws=unknown&compare=5,5,foo,9");
    expect(parsed.ws).toBe("data");
    expect(parsed.compareIds).toEqual([5, 9]);
  });
});
