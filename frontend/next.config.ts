import type { NextConfig } from "next";

const internalApiBaseUrl =
  (process.env.INTERNAL_API_BASE_URL ?? "http://127.0.0.1:8001").replace(/\/+$/, "");

const nextConfig: NextConfig = {
  async rewrites() {
    return [
      {
        source: "/api/demo/:path*",
        destination: `${internalApiBaseUrl}/:path*`,
      },
    ];
  },
};

export default nextConfig;
