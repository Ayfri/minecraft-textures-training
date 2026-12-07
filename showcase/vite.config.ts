import { defineConfig } from "vite";

/** Le modèle tourne dans serve.py : le serveur de dev lui transmet /api, la page et l'API partagent une origine, sans CORS. */
export default defineConfig({
  server: {
    proxy: { "/api": "http://127.0.0.1:8765" },
  },
});
