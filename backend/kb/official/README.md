# Official advisories

Put real, published advisories about job scams here (for example from a government cyber-crime
portal, a regulator, or a company's own "beware of fraudulent offers" page). One file per
advisory, as markdown with front matter:

```markdown
---
title: <exact title of the advisory>
source_url: <the real URL where it is published>
source_type: official
---

<a short summary of the advisory, in your own words>
```

Rules:
- `source_url` is required and must be a real, working link. `scripts/ingest_kb.py` refuses
  files without it.
- Summarise in your own words. Do not paste long quotes.
- This README is skipped by ingestion.

The folder is empty on purpose: HireGuard never invents official statements or URLs.
