# HireGuard frontend

Next.js (App Router) UI for HireGuard. See the [root README](../README.md) for the full project.

```bash
npm install
cp .env.local.example .env.local   # optional, defaults to http://localhost:8000
npm run dev                        # http://localhost:3000
```

`NEXT_PUBLIC_API_URL` points at the FastAPI backend. It is inlined at build time, so
rebuild after changing it.
