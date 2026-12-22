import { describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { resolve } from "node:path";

const dist = resolve(import.meta.dir, "../dist");

/** The engine loads in the background: wait for it, then fit a line whose result is known. */
const script = `
  for (let i = 0; i < 300 && !regressio.isWasmActive(); i++) {
    await new Promise((done) => setTimeout(done, 10));
  }
  const model = new regressio.LinearRegression().fit([1, 2, 3], [3, 5, 7]);
  console.log(JSON.stringify({
    wasm: regressio.isWasmActive(),
    slope: Number(model.coefficients[0].toFixed(9)),
  }));
`;

function runInNode(inputType: "module" | "commonjs", source: string): unknown {
  const { exitCode, stdout, stderr } = Bun.spawnSync(
    ["node", `--input-type=${inputType}`, "-e", source],
    { cwd: dist },
  );
  if (exitCode !== 0) throw new Error(stderr.toString());
  return JSON.parse(stdout.toString());
}

describe("built package in Node.js", () => {
  test("has been built", () => {
    expect(existsSync(resolve(dist, "index.cjs")), "run `bun run build` first").toBe(true);
  });

  test("import loads the WASM engine", () => {
    const source = `import * as regressio from "./index.js"; ${script}`;
    expect(runInNode("module", source)).toEqual({ wasm: true, slope: 2 });
  });

  test("require loads the WASM engine", () => {
    const source = `const regressio = require("./index.cjs"); (async () => { ${script} })();`;
    expect(runInNode("commonjs", source)).toEqual({ wasm: true, slope: 2 });
  });
});
