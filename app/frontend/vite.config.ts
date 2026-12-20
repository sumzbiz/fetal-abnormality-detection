import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The built app is served by the FastAPI backend from app/backend/static.
// During development (npm run dev) API calls are proxied to the backend on 127.0.0.1:8000.
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "../backend/static",
    emptyOutDir: true,
    assetsDir: "assets",
    chunkSizeWarningLimit: 900,
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
