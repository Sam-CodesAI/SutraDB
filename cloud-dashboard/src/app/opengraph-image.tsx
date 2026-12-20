import { ImageResponse } from "next/og";

export const alt = "SutraDB Cloud — Memory Infrastructure for AI Applications";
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
          backgroundColor: "#07090D",
          color: "#F3F7FC",
          padding: "64px",
          border: "1px solid rgba(163, 184, 207, 0.2)",
          fontFamily: "sans-serif",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "18px" }}>
          <svg width="56" height="60" viewBox="68 42 100 108" fill="none">
            <polygon
              points="118,50 158,73 158,119 118,142 78,119 78,73"
              fill="#101722"
              stroke="#36465B"
              strokeWidth="1.5"
              strokeLinejoin="round"
            />
            <path
              d="M 140 72 L 106 72 C 92 72 92 96 108 96 L 128 96 C 144 96 144 120 130 120 L 96 120"
              fill="none"
              stroke="#64D8E8"
              strokeWidth="6.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path
              d="M 108 96 L 128 96"
              fill="none"
              stroke="#CCF6FC"
              strokeWidth="2"
              strokeLinecap="round"
            />
            <circle cx="140" cy="72" r="5.5" fill="#07090D" stroke="#64D8E8" strokeWidth="2.5" />
            <circle cx="118" cy="96" r="6.5" fill="#64D8E8" stroke="#07090D" strokeWidth="2" />
            <circle cx="96" cy="120" r="5.5" fill="#07090D" stroke="#64D8E8" strokeWidth="2.5" />
          </svg>
          <div style={{ display: "flex", flexDirection: "column" }}>
            <span style={{ fontSize: "28px", fontWeight: 700, letterSpacing: "-0.02em" }}>
              SutraDB Cloud
            </span>
            <span style={{ fontSize: "16px", color: "#64D8E8", fontFamily: "monospace" }}>
              v6.3.0 · Memory Infrastructure for AI Applications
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
              lineHeight: 1.1,
              letterSpacing: "-0.03em",
            }}
          >
            <span>Give your AI apps</span>
            <span style={{ color: "#64D8E8" }}>memory that lasts.</span>
          </div>
          <div style={{ fontSize: "23px", color: "#A7B4C5" }}>
            Hybrid vector + BM25, Time-Decay RRF, TTL/superseding, and R2 durability.
          </div>
        </div>

        <div
          style={{
            display: "flex",
            gap: "36px",
            borderTop: "1px solid rgba(163, 184, 207, 0.2)",
            paddingTop: "24px",
            fontFamily: "monospace",
            fontSize: "19px",
          }}
        >
          <div style={{ display: "flex", gap: "10px" }}>
            <span style={{ color: "#64D8E8", fontWeight: 700 }}>0.372 ms</span>
            <span style={{ color: "#A7B4C5" }}>5%-Filtered</span>
          </div>
          <div style={{ display: "flex", gap: "10px" }}>
            <span style={{ color: "#F3F7FC", fontWeight: 700 }}>100%</span>
            <span style={{ color: "#A7B4C5" }}>Hybrid Hit@1</span>
          </div>
          <div style={{ display: "flex", gap: "10px" }}>
            <span style={{ color: "#42D69A", fontWeight: 700 }}>49.4 ms</span>
            <span style={{ color: "#A7B4C5" }}>Cold BQ Restart</span>
          </div>
          <div style={{ display: "flex", gap: "10px" }}>
            <span style={{ color: "#64D8E8", fontWeight: 700 }}>50K docs</span>
            <span style={{ color: "#A7B4C5" }}>Free Hobby</span>
          </div>
        </div>
      </div>
    ),
    {
      ...size,
    },
  );
}
