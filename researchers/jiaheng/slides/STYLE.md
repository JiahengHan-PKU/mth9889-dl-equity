# Deck style

Taken from the MTH 9903 capstone deck (`presentation/jiaheng/` of that project) and the rules the user gave for it.
Build with `./build.sh` (tectonic, conda env `latex`).

## Layout

- 16:9 Beamer, white background, STIX Two text and math (same face as the figures), navy structure, one orange
  accent. Footer: authors, short title, page `n/N` on main slides and `A1, A2, ...` in the appendix.
- Titles are questions or findings ("Q1. Does the impact of a trade fade over time?"), not topics.
- About 12 main pages: title, outline, one page per question, conclusion, thank you. Everything else goes to the
  appendix, reached by a button at the bottom right of the main page (`\toapp{label}{Name}`) and linked back
  (`\back{label}{Name}`).
- Layouts in `sections/main_slides.tex`: bullets plus one figure, one claim plus two figures, table plus bullets,
  conclusion rows, thank-you page.

## Text

- Each bullet is a short phrase without a period or a complete sentence with a period. Do not mix the two within one
  bullet.
- One highlight style for key phrases and numbers: bold orange, `\hl{...}`. Put it on what matters, which is often in
  the middle or end of a line, not by habit on the first words.
- No `|`, `;` or long dashes as separators in text. No "**phrase**: text" constructions.
- Plain, concrete wording ("We find no sign of fading within an hour."), numbers with units, no hype.
- No single word alone on the last line of a title, bullet or caption. Check the rendered pages.
- Every displayed equation is numbered; key equations are boxed (`\boxed{}`); terms can be explained with
  `\term{math}{meaning}`. All math in LaTeX, also inside figures.

## Figures and tables

- Every figure and table has a caption, `\figcap{Title as a finding.}{What is shown, how it is computed, the sample
  and what to look at.}` or `\tabcap{...}{...}`, so it can be read without the speaker.
- Figures are vector PDF drawn at their final size on the slide with `figures/deckstyle.py`
  (`fig = plt.figure(figsize=(W * MM, H * MM))`, half width about 66 mm, full width about 140 mm), so the 7-7.5 pt
  font on the figure is the font on the slide. Never scale a figure made for the notebook.
- Navy for the main series, orange for the highlighted one, grey for references; light grey bands for intervals.
  Axis labels and titles readable by someone new to the project; intervals are 95% stationary block bootstrap.
- Tables use booktabs (no vertical rules), with the key cell in `\hl{}`.

## Process

- Build page by page with the user: write one page, render it, look at the image, fix, then move on.
- Speaker notes and Q&A go in a separate guide (Markdown), as in the capstone.
