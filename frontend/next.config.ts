import type { NextConfig } from "next";
import path from "path";
import { fileURLToPath } from "url";

const root = path.dirname(fileURLToPath(import.meta.url));

const nextConfig: NextConfig = {
  // The repo root also has a package-lock.json, so pin Turbopack to this app.
  turbopack: {
    root,
  },
};

export default nextConfig;
