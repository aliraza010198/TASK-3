# Task 3 — AI Recommendation Logic 🎯

**DecodeLabs Industrial Training Kit | Artificial Intelligence — Project 3: Tech Stack Recommender**

## Goal
Create a simple recommendation system based on user preferences.

## The capstone assignment

The briefing deck specifies the exact application: a **Tech Stack Recommender**
that maps a user's raw skills and career goals to tools, platforms and job
roles, using `raw_skills.csv` and treating **job roles as the "items"** in the
recommendation engine.

| Spec item | Status |
|---|---|
| Input: user provides **three** skills | ✅ `MIN_SKILLS = 3`, enforced in `collect_skills()` |
| Dataset: `raw_skills.csv` | ✅ 16 job roles, 74 unique skills |
| Process: vector mapping to shared vocabulary | ✅ `normalise_skill()` + `ALIASES` |
| Weighting: TF-IDF | ✅ `compute_idf()` / `to_vector()` |
| Scoring: cosine similarity | ✅ `cosine_similarity()` |
| Output: **Top 3** career paths | ✅ `TOP_N = 3` |
| Cold start handling | ✅ `trending_roles()` + onboarding survey |

## Run it

```bash
python3 recommender.py
```

Standard library only — the TF-IDF and cosine math is written out rather than
imported, since the logic *is* the milestone.

## The 4-step ranking pipeline

```
1. INGESTION  → capture user state (min 3 skills)     collect_skills()
2. SCORING    → TF-IDF vectors + cosine similarity    recommend()
3. SORTING    → descending by score                   recommend()
4. FILTERING  → truncate to Top-N                     recommend()
```

## Why cosine similarity, not Euclidean distance

Euclidean distance is sensitive to **magnitude**. A role described by 8 skills
and a user who lists 3 sit far apart in raw distance even when they point in
the same direction. Cosine measures the **angle** between vectors — orientation,
not volume:

```
cos(A,B) = (A · B) / (‖A‖ ‖B‖)
```

`1.0` = perfectly aligned · `0.0` = nothing in common.

## Why TF-IDF, not binary flags

The deck names **Jaccard similarity** (intersection over union of tag sets) as
the naive baseline, then rejects it: binary vectors treat generic,
high-frequency words exactly like highly specific descriptive tags. `git`
appears in many roles and separates nothing, while `kubernetes` is highly
diagnostic.

The briefing's formulas, implemented exactly:

```
TF     = (count of term t in document d) / (total terms in document d)
IDF    = log(total documents / documents containing term t)
weight = TF × IDF
```

The logarithm is a **dampening effect** — the penalty for high-frequency terms
scales logarithmically rather than linearly, keeping values comparable. No
smoothing constant is added: a `+1` would compress the gap between generic and
specific terms, which is the exact effect IDF exists to create. A skill present
in *every* role scores `log(1) = 0` and contributes nothing, which is correct —
a universal skill discriminates between nothing.

## Vector mapping and the vocabulary trap

The deck warns that item features and user features **must map to the exact
same vocabulary** or the similarity math silently fails — `"Web Design"` vs
`"Frontend Development"` will never match.

`normalise_skill()` handles this: it lowercases, strips punctuation, and folds
aliases so `k8s` → `kubernetes`, `ci/cd` → `ci cd`, `ML` → `machine learning`,
`JS` → `javascript`. Skills outside the vocabulary are reported and dropped
rather than silently ignored.

## Worked example (the deck's own example)

Input `["Python", "Cloud Computing", "Automation"]`:

| Rank | Role | Cosine |
|---|---|---|
| 1 | DevOps Engineer | 0.326 |
| 2 | Site Reliability Engineer | 0.315 |
| 3 | QA Automation Engineer | 0.273 |

And a sharper profile, `["javascript", "react", "css", "ui"]`:

| Rank | Role | Cosine |
|---|---|---|
| 1 | Frontend Developer | **0.715** |
| 2 | Full Stack Developer | 0.382 |
| 3 | Mobile Developer | 0.095 |

Each result also prints the **skills to learn** — the gap between the user's
profile and the role's full skill set.

## The cold start problem

A brand-new user has a profile vector of zeros, and any item vector multiplied
by a zero vector is zero — the similarity math cannot run. Two bypasses are
implemented:

- **Onboarding survey** — the engine refuses to proceed on fewer than 3 skills, forcing the ingestion step rather than starting cold.
- **Trending fallback** — `trending_roles()` ranks by global demand (roles whose skills are broadly required across the catalogue) when there is no usable profile. Reachable any time by typing `trending`.

Item cold start is handled for free: content-based filtering can recommend a
newly added role immediately from its metadata, with no interaction history.

## Commands

- `vocab` — list the known skill vocabulary, most distinctive first
- `trending` — cold-start fallback to globally in-demand roles
- `quit` — exit (Ctrl+C / EOF also exit cleanly)

## Key Skills demonstrated
Logic building, pattern matching, vector mapping, TF-IDF, cosine similarity,
recommendation concepts.
