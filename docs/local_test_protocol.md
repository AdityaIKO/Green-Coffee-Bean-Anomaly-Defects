# Local test set: photo protocol (optional)

Goal: 200 to 300 green beans bought in Yogyakarta, photographed with a phone, each bean labelled by a
grader or cupper. This set is used only for testing, never for training.

## Beans
- Buy 2 to 3 lots (about 100 g each), ideally one Arabica and one Robusta, from different sellers.
  Record seller, origin on the label, price and date.
- Aim for a mix: about half normal beans and half defects (black, partial black, brown/sour, broken,
  coffee cherry, insect damage). Ask the grader to pick defect beans out of a larger sample if needed.

## Set-up
- Phone: rear main camera, no zoom, no portrait mode, no filters. Note the phone model.
- Background: one sheet of plain matte white paper (A4). Keep the same sheet for every photo.
- Light: daylight from a window, no direct sun, or one LED desk lamp. No flash. Avoid hard shadows.
- Distance: phone held flat, parallel to the paper, about 20 to 25 cm above it (a stack of books helps).
- Layout: 20 to 30 beans per photo in a loose grid, at least one bean width apart, none touching.
- Put a small paper label with the photo number in a corner of each photo.

## Shots
- Photograph each grid once, then flip every bean and photograph again (both sides; the dual-sided
  study found many defects only on one side).
- Take one extra photo of a grey or white card alone under the same light, for colour checks.

## Labels
- The grader writes one label per bean on a printed grid sheet that matches the photo layout:
  normal, peaberry, full black, partial black, brown/sour, broken, coffee cherry, insect damage, other.
- Record the grader's name, role and experience (with consent), and the date.
- Weigh each lot and note its total SNI defect value if the grader computes it.

## Files
- Copy the original photos (no editing) to `data/raw/local_yogyakarta/photos/`.
- Type the grid sheets into `data/raw/local_yogyakarta/labels.csv`
  with columns: photo, row, col, side, label, grader.
- Do not upload these photos anywhere public until we decide on the release licence.
