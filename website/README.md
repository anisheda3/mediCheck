# SciFact Claim Checker — website

React + TypeScript + Vite + Tailwind front end for the P08 claim checker. It has two modes:

- **Showcase (always on, no GPU):** all 300 frozen test claims, pre-computed from the final Colab run. The site replays
  each one stage by stage: retrieved abstracts, every sentence's evidence score, the judge's probabilities, the verdict,
  the quotes. The data is in `public/data/`, exported from the final Colab run's logs.
- **Live:** connect the FastAPI backend (`../Claim_Checker_app/api/server.py`) running on a Colab T4
  (`../Claim_Checker_app/Colab_launch_api.ipynb`). New claims stream in agent by agent. Other live-only features:
  - ablation settings;
  - "find papers";
  - emailing a report with human approval.

  Connect with the **Showcase / Live** button, or open the site with `?api=<backend link>`.

Pages:
- **Check:** the claim checker.
- **Twin claims:** the 23 test pairs with the same abstract and opposite claims.
- **Results:** metrics, the 0.548 → 0.777 journey, baselines and ablations, the error breakdown.
- **How it works:** the agents, the key decisions, the architecture diagrams.

## Develop
```bash
npm install
npm run dev          # http://localhost:5173
npm run build        # static site in dist/ (works from any sub-path, e.g. GitHub Pages)
```

## Deploy (GitHub Pages)
1. Push the repository to GitHub.
2. Go to **Settings → Pages → Source: GitHub Actions**.

`.github/workflows/deploy-website.yml` builds and publishes the site on every push to `main` that changes `website/`.

The live site is https://anisheda3.github.io/mediCheck/. `../Claim_Checker_app/Colab_launch_api.ipynb` prints a ready-made
`…?api=…` link that opens it already connected.
