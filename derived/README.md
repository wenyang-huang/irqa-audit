# derived/

All files here are **derived numeric measurements**; no images are included.
Licence: CC BY 4.0, see `../LICENSE-DATA`.

| File | Contents |
|---|---|
| `retargetme_cl_distances.csv` | 37 images x 8 operators, MPEG-7 CL distance (our implementation) |
| `nrid_cl_distances.csv` | 35 images x 5 operators, same pipeline |
| `per_image_tau.csv` | Per-image Kendall tau (metric vs. subjective), both libraries side by side |
| `nrid_votes.csv` | NRID vote counts per image and operator (transcribed from `user_study.html`, for verification only) |

`ratio` is the resizing factor; `cl_distance` is the Euclidean distance between CL
descriptors (primary formulation). Original images and third-party `.mat` files are
not redistributed here; obtain them from the original authors with `fetch_data.py`.
