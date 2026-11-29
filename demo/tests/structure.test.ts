import { describe, expect, it } from "vitest";
import { bonds, formula, parseXYZ, wrapForDisplay } from "../src/structure";

const water = `3
a water molecule
O 0.0 0.0 0.0
H 0.757 0.586 0.0
H -0.757 0.586 0.0
`;

describe("XYZ", () => {
  it("reads a plain XYZ file without a cell", () => {
    const s = parseXYZ(water, "w.xyz");
    expect(s.numbers).toEqual([8, 1, 1]);
    expect(Array.from(s.positions.slice(3, 6))).toEqual([0.757, 0.586, 0]);
    expect(s.pbc).toEqual([false, false, false]);
    expect(s.cell.every((x) => x === 0)).toBe(true);
    expect(formula(s.numbers)).toBe("H2O");
  });

  it("reads the cell and pbc of extended XYZ", () => {
    const s = parseXYZ(
      `2\nLattice="5.43 0 0 0 5.43 0 0 0 5.43" Properties=species:S:1:pos:R:3 pbc="T T F"\nSi 0 0 0\nSi 1.3575 1.3575 1.3575\n`,
    );
    expect(s.cell).toEqual([5.43, 0, 0, 0, 5.43, 0, 0, 0, 5.43]);
    expect(s.pbc).toEqual([true, true, false]);
  });

  it("accepts atomic numbers and rejects bad input", () => {
    expect(parseXYZ("1\n\n8 0 0 0\n").numbers).toEqual([8]);
    expect(() => parseXYZ("2\n\nO 0 0 0\n")).toThrow(/2 atom lines/);
    expect(() => parseXYZ("1\n\nXx 0 0 0\n")).toThrow(/unknown element/);
    expect(() => parseXYZ("1\n\nO 0 zero 0\n")).toThrow(/bad coordinate/);
    expect(() => parseXYZ("one\n")).toThrow(/number of atoms/);
  });
});

describe("bonds and wrapping", () => {
  it("bonds O-H but not H-H, and no metal bonds", () => {
    const s = parseXYZ(water);
    expect(Array.from(bonds(s.numbers, s.positions))).toEqual([0, 1, 0, 2]);
    expect(bonds([29, 29], [0, 0, 0, 2.5, 0, 0]).length).toBe(0);
  });

  it("moves whole molecules back into the cell", () => {
    const cell = [10, 0, 0, 0, 10, 0, 0, 0, 10];
    // a water molecule that diffused one box length out along x, its H across the face
    const pos = Float64Array.from([10.2, 5, 5, 10.957, 5.586, 5, 9.443, 5.586, 5]);
    const b = bonds([8, 1, 1], pos);
    const shown = wrapForDisplay(pos, b, cell, [true, true, true]);
    expect(shown[0]).toBeCloseTo(0.2, 5);
    expect(shown[3]).toBeCloseTo(0.957, 5);
    expect(shown[6]).toBeCloseTo(-0.557, 5); // kept with its molecule, not wrapped alone
    // not periodic along x: left alone
    const kept = wrapForDisplay(pos, b, cell, [false, true, true]);
    expect(kept[0]).toBeCloseTo(10.2, 5);
  });
});
