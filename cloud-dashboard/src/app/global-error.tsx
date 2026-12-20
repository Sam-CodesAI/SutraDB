"use client";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <html lang="en" className="dark">
      <body
        style={{
          margin: 0,
          minHeight: "100vh",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          background: "#07090D",
          color: "#F3F7FC",
          fontFamily: "system-ui, -apple-system, sans-serif",
          padding: "1rem",
        }}
      >
        <div
          style={{
            maxWidth: "28rem",
            width: "100%",
            borderRadius: "1rem",
            border: "1px solid rgba(163,184,207,0.16)",
            background: "#101722",
            padding: "2rem",
            textAlign: "center",
          }}
        >
          <h1 style={{ margin: 0, fontSize: "1.25rem", fontWeight: 600 }}>
            SutraDB Cloud encountered an error
          </h1>
          <p style={{ marginTop: "0.75rem", fontSize: "0.875rem", color: "#A7B4C5", lineHeight: 1.6 }}>
            Please retry to reload the application.
          </p>
          {error.digest && (
            <p style={{ marginTop: "0.5rem", fontSize: "0.75rem", color: "#8696AC", fontFamily: "monospace" }}>
              Ref: {error.digest}
            </p>
          )}
          <button
            type="button"
            onClick={reset}
            style={{
              marginTop: "1.25rem",
              padding: "0.55rem 1rem",
              borderRadius: "0.5rem",
              border: "none",
              background: "#64D8E8",
              color: "#061015",
              fontWeight: 600,
              fontSize: "0.875rem",
              cursor: "pointer",
            }}
          >
            Reload app
          </button>
        </div>
      </body>
    </html>
  );
}
