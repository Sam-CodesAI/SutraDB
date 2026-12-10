import { ImageResponse } from "next/og";

export const alt = "SutraDB Cloud — Hybrid Vector + BM25 Search at 32x Less RAM";
export const size = {
  width: 1200,
  height: 630,
};
export const contentType = "image/png";

export default function OpenGraphImage() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          backgroundColor: "#09090B",
          color: "#FAFAFA",
          padding: "64px",
          border: "1px solid #27272A",
          fontFamily: "sans-serif",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "18px" }}>
          <svg width="56" height="56" viewBox="0 0 40 40" fill="none">
            <path
              d="M18.6 2.8 C19.45 2.3 20.55 2.3 21.4 2.8 L34.2 10.2 C35.05 10.7 35.5 11.6 35.5 12.6 L35.5 27.4 C35.5 28.4 35.05 29.3 34.2 29.8 L21.4 37.2 C20.55 37.7 19.45 37.7 18.6 37.2 L5.8 29.8 C4.95 29.3 4.5 28.4 4.5 27.4 L4.5 12.6 C4.5 11.6 4.95 10.7 5.8 10.2 Z"
              fill="#111114"
              stroke="#27272A"
              strokeWidth="1.5"
            />
            <path
              d="M 12.5 27.5 C 12.5 17, 27.5 23, 27.5 12.5"
              stroke="#F59E0B"
              strokeWidth="2.6"
              strokeLinecap="round"
            />
            <circle cx="20" cy="20" r="3.4" fill="#F59E0B" />
            <circle cx="27.5" cy="12.5" r="3.1" fill="#09090B" stroke="#F59E0B" strokeWidth="2" />
            <circle cx="12.5" cy="27.5" r="3.1" fill="#09090B" stroke="#F59E0B" strokeWidth="2" />
          </svg>
          <div style={{ display: "flex", flexDirection: "column" }}>
            <span style={{ fontSize: "28px", fontWeight: 700, letterSpacing: "-0.02em" }}>
              SutraDB Cloud
            </span>
            <span style={{ fontSize: "16px", color: "#F59E0B", fontFamily: "monospace" }}>
              v6.2.0 · Managed Hybrid Vector Engine
            </span>
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              fontSize: "54px",
              fontWeight: 700,
              lineHeight: 1.12,
              letterSpacing: "-0.03em",
            }}
          >
            <span>Hybrid Vector + BM25 Search</span>
            <span style={{ color: "#F59E0B" }}>at 32x Less RAM</span>
          </div>
          <div style={{ fontSize: "24px", color: "#A1A1AA" }}>
            RoaringBitmap filtering, Time-Decay RRF, and Cloudflare R2 durability.
          </div>
        </div>

        <div
          style={{
            display: "flex",
            gap: "36px",
            borderTop: "1px solid #27272A",
            paddingTop: "24px",
            fontFamily: "monospace",
            fontSize: "20px",
          }}
        >
          <div style={{ display: "flex", gap: "10px" }}>
            <span style={{ color: "#F59E0B", fontWeight: 700 }}>0.18 ms</span>
            <span style={{ color: "#A1A1AA" }}>1%-Filtered</span>
          </div>
          <div style={{ display: "flex", gap: "10px" }}>
            <span style={{ color: "#FAFAFA", fontWeight: 700 }}>32x</span>
            <span style={{ color: "#A1A1AA" }}>BQ-HNSW</span>
          </div>
          <div style={{ display: "flex", gap: "10px" }}>
            <span style={{ color: "#22C55E", fontWeight: 700 }}>193 ms</span>
            <span style={{ color: "#A1A1AA" }}>Cold LSM Restart</span>
          </div>
          <div style={{ display: "flex", gap: "10px" }}>
            <span style={{ color: "#F59E0B", fontWeight: 700 }}>50K docs</span>
            <span style={{ color: "#A1A1AA" }}>Free Hobby</span>
          </div>
        </div>
      </div>
    ),
    {
      ...size,
    },
  );
}
