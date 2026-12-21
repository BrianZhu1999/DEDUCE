# DEDUCE scientific web page

**Deductive Equation Discovery Under Conservation and Equivariance (DEDUCE)**

This is a static scientific presentation page for the DEDUCE study. It introduces the central idea of combining induction from field data with deduction from symmetry and conservation, then presents three supplementary films:

- Supplementary Movie 1: Transport law
- Supplementary Movie 2: Navier–Stokes equations
- Supplementary Movie 3: Einstein field equations

The page uses a dark, restrained scientific palette and a black-hole image as the only hero artwork. Each film is shown in a wide 16:9 player with its original two-second title card and a direct link to the MP4 file.

## Files

- `index.html` — page structure, bilingual copy and film links
- `styles.css` — responsive layout, typography and colour system
- `app.js` — English-default language switcher
- `assets/videos/` — covered supplementary movies
- `assets/videos/original/` — pre-cover source movies
- `assets/covers/` — still frames used as video posters

## Local preview

From this directory, run:

```powershell
python -m http.server 4174
```

Then open `http://localhost:4174/index.html`.

## GitHub Pages

This directory is deployed by the repository workflow at `/.github/workflows/pages.yml`. No build step or framework is required. Keep the relative `assets/` paths unchanged so the videos and poster frames work under the repository subpath.
