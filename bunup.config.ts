import { defineConfig } from "bunup";

const shared = { entry: "src/index.ts", dts: true };

export default defineConfig([
  { ...shared, name: "esm", format: "esm" },
  {
    ...shared,
    name: "cjs",
    format: "cjs",
    clean: false, // the first configuration has cleaned dist/
    // Bun writes the path of the source file on the build machine in place of `import.meta.url` in
    // CommonJS, where the .wasm file cannot be found.
    define: { "import.meta.url": "__moduleUrl" },
    banner: 'const __moduleUrl = require("node:url").pathToFileURL(__filename).href;',
  },
]);
