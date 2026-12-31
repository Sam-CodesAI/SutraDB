import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import { ThemeProvider } from "@/components/ThemeProvider";
import { ToastProvider } from "@/components/ToastProvider";
import "./globals.css";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
  display: "swap",
});

const googleVerification = process.env.NEXT_PUBLIC_GOOGLE_SITE_VERIFICATION;

export const metadata: Metadata = {
  metadataBase: new URL("https://sutradb-cloud.vercel.app"),
  title: {
    default: "SutraDB — AI Agent Memory, Embedded Rust Hybrid Vector + BM25 DB & MCP Server",
    template: "%s · SutraDB",
  },
  description:
    "SutraDB is an open-source (MIT) embedded Rust hybrid vector + BM25 + time-decay memory engine and MCP server for AI agents (Python, Node, Rust). 0.181 ms 1%-filtered and 0.377 ms 5%-filtered on 50K × 768d, zero Docker locally or managed cloud.",
  openGraph: {
    title: "SutraDB — AI Agent Memory, Embedded Rust Hybrid Vector + BM25 DB & MCP Server",
    description:
      "Embedded Rust hybrid vector + BM25 + time-decay memory engine for AI agents (unrelated to enterprise SQL DBs). Run npx -y sutradb-mcp locally at $0 or on SutraDB Cloud.",
    siteName: "SutraDB Cloud",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "SutraDB — AI Agent Memory, Rust Hybrid Vector + BM25 DB & MCP Server",
    description:
      "0.377 ms 5%-filtered (100% R@10), 100% Hybrid Hit@1, Time-Decay RRF, logical-key correct() + TTL, and npx -y sutradb-mcp (0.2.3).",
  },
  verification: googleVerification ? { google: googleVerification } : undefined,
};

const THEME_INIT_SCRIPT = `(function(){try{var t=localStorage.getItem('sutra-theme')||'dark';var r=t==='system'?(window.matchMedia&&window.matchMedia('(prefers-color-scheme: light)').matches?'light':'dark'):t;var h=document.documentElement;if(r==='light'){h.classList.remove('dark');h.classList.add('light');}else{h.classList.remove('light');h.classList.add('dark');}}catch(e){}})();`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${inter.variable} ${jetbrainsMono.variable} dark h-full antialiased`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      </head>
      <body className="min-h-full bg-[var(--canvas)] text-[var(--text)] font-sans flex flex-col selection:bg-[var(--brand)]/25 selection:text-[var(--text)]">
        <ThemeProvider>
          <ToastProvider>{children}</ToastProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
