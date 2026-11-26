import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// base "./": the built site works from any path, e.g. https://<user>.github.io/<repo>/ on GitHub Pages
export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
});
