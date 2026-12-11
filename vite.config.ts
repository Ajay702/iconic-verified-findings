import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// The app lives in web/; "@/..." resolves to web/src (root-relative path).
export default defineConfig({
  root: "web",
  plugins: [react(), tailwindcss()],
  resolve: { alias: [{ find: /^@\//, replacement: "/src/" }] },
  build: { outDir: "../dist", emptyOutDir: true, chunkSizeWarningLimit: 1200 },
});
