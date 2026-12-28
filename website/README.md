# Project Website

Static GitHub Pages site for this project, built in the Pyrlyn visual system (`pyrlyn/brand`) and wired directly to the Obsidian documentation vault in `../docs/`.

## Build locally

Requires Node.js 20+ (no external packages needed):

```bash
node website/build.mjs
```

Output is written to `website/dist/`. Preview locally:

```bash
python3 -m http.server -d website/dist 4321
```
