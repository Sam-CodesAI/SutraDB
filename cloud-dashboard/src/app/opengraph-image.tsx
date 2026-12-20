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
          <svg width="56" height="60" viewBox="68 42 100 108" fill="none">
            <polygon
              points="118,50 158,73 158,119 118,142 78,119 78,73"
              fill="#111114"
              stroke="#27272A"
              strokeWidth="1.5"
              strokeLinejoin="round"
            />
            <path
              d="M 140 72 L 106 72 C 92 72 92 96 108 96 L 128 96 C 144 96 144 120 130 120 L 96 120"
              fill="none"
              stroke="#F59E0B"
              strokeWidth="6.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path
              d="M 108 96 L 128 96"
              fill="none"
              stroke="#FDE68A"
              strokeWidth="2"
              strokeLinecap="round"
            />
            <circle cx="140" cy="72" r="5.5" fill="#09090B" stroke="#F59E0B" strokeWidth="2.5" />
            <circle cx="118" cy="96" r="6.5" fill="#F59E0B" stroke="#09090B" strokeWidth="2" />
            <circle cx="96" cy="120" r="5.5" fill="#09090B" stroke="#F59E0B" strokeWidth="2.5" />
          </svg>
          <div style={{ display: "flex", flexDirection: "column" }}>
            <span style={{ fontSize: "28px", fontWeight: 700, letterSpacing: "-0.02em" }}>
              SutraDB Cloud
            </span>
            <span style={{ fontSize: "16px", color: "#F59E0B", fontFamily: "monospace" }}>
              v6.3.0 · Managed Hybrid Vector Engine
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
            <span style={{ color: "#F59E0B", fontWeight: 700 }}>0.372 ms</span>
            <span style={{ color: "#A1A1AA" }}>5%-Filtered</span>
          </div>
          <div style={{ display: "flex", gap: "10px" }}>
            <span style={{ color: "#FAFAFA", fontWeight: 700 }}>100%</span>
            <span style={{ color: "#A1A1AA" }}>Hybrid Hit@1</span>
          </div>
          <div style={{ display: "flex", gap: "10px" }}>
            <span style={{ color: "#22C55E", fontWeight: 700 }}>49.4 ms</span>
            <span style={{ color: "#A1A1AA" }}>Cold BQ Restart</span>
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
