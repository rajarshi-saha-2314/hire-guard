# HireGuard

AI-powered fake job offer detector for students and freshers in India. The full README is written in Phase 13.

## Production configuration

- **Database (Neon):** set `DATABASE_URL` to the Neon connection string with `?sslmode=require`. A `postgresql://` URL is switched to the psycopg driver automatically, and with `APP_ENV=production` a remote URL without `sslmode` gets `sslmode=require`. Connections are pinged before use (`pool_pre_ping`) and recycled after 5 minutes, because Neon closes idle connections when it scales to zero.
- **Redis (Upstash):** set `REDIS_URL` to the TLS URL, which starts with `rediss://` (two s).
- **Cold starts:** the free backend sleeps when idle. The frontend shows "Waking up the server, this can take up to a minute…" when a request takes more than 5 seconds.
