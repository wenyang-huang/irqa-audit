# Data provenance and redistribution boundary (NOTICE)

This file records a **point-by-point** licence check and the resulting decision on
what is and is not shipped. Check performed: 2026-12-08.

## 1 What was checked

| Item | Where | Result |
|---|---|---|
| RetargetMe archive | Every entry name in `dataset-20110512.zip` (594,806,165 B) | **No** `LICENSE` / `COPYING` / `README` of any kind |
| RetargetMe download page | Full text of `download.html` (5,079 chars) | **No** terms-of-use, licence, or restriction paragraph — only links and technical notes |
| RetargetMe paper | SIGGRAPH Asia 2010, full text | Acknowledges that images were "provided by flickr users (some CC-licensed)"; **no licence for the dataset itself** |
| NRID project page | Full text of `NRID.html` | **No** licence paragraph — only download links (archive, saliency maps, attribute table) |
| NRID archive | Entry names in `NRID20130902.zip` | **No** licence file |

Conclusion: **neither dataset carries an explicit licence.** Absent a licence, the
safe reading is that copyright defaults to *all rights reserved*. This repository
therefore **does not redistribute the original images or any upstream `.mat`
files.**

## 2 What this repository does ship

Shipped (our own output):

1. All code, MIT.
2. **Derived measurements**: metric distances we computed from publicly
   downloadable images, the per-image Kendall tau derived from them, and summary
   statistics for both libraries. CC BY 4.0.
3. **Transcribed aggregate vote counts** (NRID votes per image and operator),
   with the source file and its SHA-256 recorded; for verification only, rights
   remain with the original authors.
4. A download manifest with SHA-256 checksums, so the raw data can be re-obtained
   from the **original authors' servers**.

Not shipped: any `.png`/`.jpg` image, and any upstream `.mat`, `.sql`, or `.xlsx`
file.

## 3 Why derived numbers can be shipped

- The values are our own computational output, not a reproduction of the
  copyrightable expression (the images).
- They contain no pixels and cannot substitute for the original dataset.
- The claim that they are still "a substantial part extracted from a database"
  remains arguable in some jurisdictions (e.g. the EU sui generis database
  right), so three safeguards apply:

## 4 Three restrictions

1. **No claim of rights.** This repository claims no rights in the derived values
   beyond those of the original authors, and carries the original attribution.
2. **Verification use only.** The derived values are licensed for checking the
   conclusions of this work, not for reconstructing or replacing the original
   datasets.
3. **Removal on request.** If an original author objects, the affected files will
   be removed in the next release and the change documented in the release notes.
   Requests can be raised as an issue on this repository.

## 5 Citation

If you use the material here, please cite the original datasets as well:

- RetargetMe: M. Rubinstein, D. Gutierrez, O. Sorkine, A. Shamir,
  *A Comparative Study of Image Retargeting*, ACM TOG (SIGGRAPH Asia), 2010.
- NRID: C.-C. Hsu, C.-W. Lin, Y. Fang, W. Lin, *Objective Quality Assessment for
  Image Retargeting Based on Perceptual Geometric Distortion and Information
  Loss*, IEEE JSTSP 8(3): 377–389, 2014.
