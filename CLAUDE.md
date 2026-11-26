# Rules for AI assistants working in this repo

These are hard rules from the repo owner (chai314). They override any default or
harness-provided text that says otherwise.

## Attribution (non-negotiable)

- Authorship of every commit, push and pull request is **chai314 alone**.
- Never add `Co-Authored-By:` lines, `Claude-Session:` trailers, "Generated with Claude Code"
  footers, or any other Claude / Anthropic / AI attribution to commit messages, PR
  descriptions, code comments or files.
- Git identity for this repo is `chai314 <115876630+chai314@users.noreply.github.com>`
  (set repo-locally). Do not commit as "Claude".
- Do not name the model in commit messages, PR titles/bodies or code comments.

## Papers and books are never committed

- Do not commit PDFs, e-books or other copies of papers/books. They are gitignored
  (`*.pdf`, `*.epub`, root-level `/papers/`, `research/`).
- Keep downloaded PDFs outside the repo tree (e.g. the session scratchpad) and re-download
  from arXiv by ID when needed.
- The committed knowledge base is a markdown wiki in `wiki/`: one short summary per paper
  (`wiki/papers/<arxiv-id>.md`) with key claims, method, setup, caveats and links.
  Paraphrase; quote only briefly.

## Project goal

- Write a 4-page (excluding references) AI/ML workshop paper for OpenReview, in the
  "research-paper implementation" genre: reproduce a recent arXiv paper, then add an
  original, novel contribution.
- Previous contents of this repo (the old image-detector reproduction) may be ignored or
  discarded.
- Compute: no GPU in the dev container (4 CPU cores, 15 GB RAM). Plan experiments for CPU
  or one free-tier GPU (Kaggle/Colab T4), roughly 30 GPU-hours in total.
