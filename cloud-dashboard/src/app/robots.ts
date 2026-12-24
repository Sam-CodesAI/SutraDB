import type { MetadataRoute } from "next";

const SITE_URL = "https://sutradb-cloud.vercel.app";

export default function robots(): MetadataRoute.Robots {
  return {
    rules: [
      {
        userAgent: "*",
        allow: ["/", "/docs", "/privacy", "/terms", "/llms.txt"],
        disallow: [
          "/api/",
          "/admin",
          "/dashboard",
          "/onboarding",
          "/login",
          "/signup",
          "/mfa-verify",
          "/verify-email",
        ],
      },
    ],
    sitemap: `${SITE_URL}/sitemap.xml`,
    host: SITE_URL,
  };
}
