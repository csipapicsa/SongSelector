# Are the map's groups real? Stability of the neighbour communities

*2026-12-15. 3,380 analysed tracks, 3,016 after removing duplicate files; AllMusicCaps CLAP vectors, the model the map
uses. Notebook: [research/experiments/grouping/stability.ipynb](../../research/experiments/grouping/stability.ipynb);
numbers: [2026-12-15_group_stability.json](../../research/results/2026-12-15_group_stability.json).*

## Question

*Neighbour communities* (Louvain on the 10-nearest-neighbour graph) always returns groups, also from data that has
none. Would the same tracks still be grouped together if the library were slightly different?

The idea comes from Garrido et al. 2026, [Network methods outperform PCA in recovering dimensional structure from large
language model item embeddings](https://doi.org/10.1038/s44271-026-00559-9). Their graph method finds the number of
groups that PCA rules overestimate, and a bootstrap step removes items that keep changing groups. The app never used PCA
to count groups, so their main warning does not apply here; the bootstrap step does.

## Method

- 100 random subsets of 80 % of the tracks, each grouped from scratch; agreement = mean adjusted Rand index (ARI) over
  pairs of subsets. 1 = identical, 0 = chance.
- **Control:** one Gaussian cloud with the library's mean and covariance (3 draws, 20 subsets each). Same overall shape,
  no groups. Only the part above the control is evidence of groups.
- Duplicate files removed first: copies always land together and flatter every score.
- Per group: Jaccard overlap with the best matching group of each subset (Hennig 2007: above 0.75 a real pattern,
  below 0.6 not to be trusted).

## Results

| Resolution | Groups | Other seed only | 80 % subsets | Control |
|---|---|---|---|---|
| 0.3 | 5 | 0.76 | 0.74 | 0.49 |
| **0.5** | **6** | **0.81** | **0.76** | **0.47** |
| 0.7 | 10 | 0.64 | 0.60 | 0.46 |
| 1.0 (app default) | 14 | 0.61 | 0.54 | 0.41 |
| 2.0 | 22 | 0.67 | 0.56 | 0.33 |

- **Resolution 0.5 is the steadiest and the farthest above the control.** The default, 1.0, is among the closest to the control.
- **Drum & bass is one solid group.** At 0.5 its overlap is 1.00 (50 subsets, checked separately); at 0.7 it is cut in
  two and 248 tracks keep changing sides.
- **Breaks and house are closer to a continuum.** On the 2,279 tracks outside drum & bass the agreement at 0.5 is 0.59
  (7 groups; control 0.49 with 4 groups, 0.40 with 6).
- At 0.7, 1 of 11 groups is above 0.75, 3 are between 0.6 and 0.75, 7 are below 0.6. A third of the tracks (33 %) spend
  more than a quarter of the subsets in another group.
- Tracks with a stability below 0.5 match their group's main style in 65 % of the cases; all others in 87-90 %.

Steadier variants, same 30 subsets, compared at the same number of groups (standard error about 0.01):

| Method | Groups | Agreement | On the control | Genre agreement (AMI) | Time, 3,380 tracks |
|---|---|---|---|---|---|
| As now, resolution 0.5 | 6.3 | 0.76 | 0.48 | 0.51 | 0.5 s |
| Best of 10 runs, 0.5 | 6.6 | 0.79 | 0.53 | 0.51 | 3.1 s |
| 30 neighbours, 0.7 | 6.4 | 0.79 | 0.50 | 0.52 | 0.6 s |
| **Both, 0.7** | **6.4** | **0.85** | **0.51** | **0.52** | **5.8 s** |
| k-means, same count | 6.3 | 0.71 | 0.60 | 0.50 | not measured |

Times are one run each, at resolution 0.7. "Both" is steadier, not closer to the genres. At 5 groups (both, 0.5) the
control rises too (0.67), so there the gain is not shown to be about the music.

## Limits

One library, one model. Genre tags cover 62 % of the tracks with three broad styles. No listening test. The groups are
made without duplicate files, so they differ from those in the app: with the copies in, the same tracks are grouped
with an agreement of 0.55, about as much change as another seed gives (0.64).

## What it suggests (not decided)

1. A lower default resolution, 0.5 instead of 1.0. One number, no new code.
2. 30 neighbours and the best of 10 runs. Groups would change less when tracks are added, for about 5 s more.
3. Show per track how firmly it sits in its group; tracks between two groups are candidates for moving from one style
   to another. Untested: whether a DJ hears them that way.
