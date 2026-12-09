import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // `npm run build` writes a static site to out/, which the FastAPI backend serves
  // at http://localhost:8000/ so the app runs as one program. `npm run dev` is unchanged.
  output: "export",
  // Pages are written as settings/index.html, so the backend can serve /settings/
  // while GET /settings stays the settings API.
  trailingSlash: true,
};

export default nextConfig;
