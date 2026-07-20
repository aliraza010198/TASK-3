"""
Project 3: AI Recommendation Logic - The Tech Stack Recommender
DecodeLabs Industrial Training Kit - Artificial Intelligence

Capstone assignment (from the Project 3 briefing deck):
    Build a Tech Stack Recommender that maps a user's raw skills and career
    goals to a specific set of tools, platforms and job roles, using
    raw_skills.csv and treating job roles as the "items" in the engine.

The 4-step ranking pipeline:
    1. INGESTION - capture the user state (minimum THREE skills, per the spec)
    2. SCORING   - TF-IDF vectors + cosine similarity against every role
    3. SORTING   - descending by score
    4. FILTERING - truncate to a Top-N list to prevent choice overload

Why cosine similarity and not Euclidean distance:
    Euclidean distance is sensitive to magnitude. A role described by 8 skills
    and a user listing 3 sit far apart in raw distance even when they point the
    same way. Cosine measures the ANGLE between the two vectors, so it compares
    orientation - what the user is about - rather than how much was typed.

        cos(A,B) = (A . B) / (||A|| * ||B||)

    1.0 = perfectly aligned, 0.0 = nothing in common.

Why TF-IDF and not raw binary flags:
    A binary vector treats every skill as equally informative. But "git" appears
    in half the roles and separates nothing, while "kubernetes" is highly
    diagnostic. IDF down-weights the common terms and lets the rare, specific
    ones drive the match.

Implemented with the standard library only - the mathematics is written out
rather than imported, since the point of this milestone is the logic itself.

Run with:  python3 recommender.py
"""

import csv
import math
import os

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_skills.csv")

MIN_SKILLS = 3     # the specification's minimum for sufficient data density
TOP_N = 3          # "Top 3 most relevant career paths"


# ---------------------------------------------------------------------------
# VECTOR MAPPING
#
# Item features and user features must map to the exact same vocabulary, or
# the similarity math silently fails. Both go through normalise_skill().
# ---------------------------------------------------------------------------

# Maps the many ways a human writes a skill onto one canonical vocabulary term.
ALIASES = {
    "ml": "machine learning", "machinelearning": "machine learning",
    "ai": "machine learning", "deeplearning": "deep learning",
    "dl": "deep learning", "neural networks": "deep learning",
    "js": "javascript", "ts": "typescript", "reactjs": "react",
    "node": "javascript", "nodejs": "javascript",
    "py": "python", "python3": "python",
    "postgres": "sql", "mysql": "sql", "databases": "databases",
    "db": "databases", "nosql": "databases", "mongodb": "databases",
    "k8s": "kubernetes", "cicd": "ci cd", "ci/cd": "ci cd",
    "aws": "aws", "amazon web services": "aws", "gcp": "cloud",
    "google cloud": "cloud", "cloud computing": "cloud", "azure": "azure",
    "c++": "cpp", "cplusplus": "cpp", "c#": "csharp", "csharp": "csharp",
    "ui/ux": "ui", "uiux": "ui", "user interface": "ui",
    "user experience": "ux", "figma": "figma",
    "pentesting": "penetration testing", "infosec": "security",
    "cyber security": "security", "cybersecurity": "security",
    "data science": "data analysis", "analytics": "data analysis",
    "stats": "statistics", "viz": "visualization",
    "shell": "bash", "scripting": "automation",
    "qa": "testing", "test automation": "testing",
    "ios development": "ios", "android development": "android",
}


def normalise_skill(raw):
    """Lowercase, strip, and fold aliases onto the shared vocabulary."""
    s = raw.strip().lower()
    s = s.replace("-", " ").replace("_", " ")
    s = " ".join(s.split())          # collapse internal whitespace
    return ALIASES.get(s, s)


# ---------------------------------------------------------------------------
# STEP 1a: LOAD THE ITEM CATALOGUE
# ---------------------------------------------------------------------------

def load_roles(path=DATA_FILE):
    """Read raw_skills.csv and return the job roles as documents of skills."""
    roles = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            skills = [normalise_skill(s) for s in row["skills"].split(";") if s.strip()]
            roles.append({
                "role": row["role"].strip(),
                "skills": skills,
                "tools": row["tools"].strip(),
            })
    return roles


# ---------------------------------------------------------------------------
# STEP 2a: TF-IDF WEIGHTING
# ---------------------------------------------------------------------------

def compute_idf(roles):
    """
    IDF(term) = log(total_documents / documents_containing_term)

    A skill in every role scores ~0 (it separates nothing).
    A skill in one role scores high (it is highly diagnostic).
    """
    total_docs = len(roles)
    doc_frequency = {}

    for role in roles:
        for skill in set(role["skills"]):
            doc_frequency[skill] = doc_frequency.get(skill, 0) + 1

    # The briefing's formula exactly: IDF = log(Total Documents / Documents
    # with term t). No smoothing constant - adding one would compress the gap
    # between generic and specific terms, which is the whole effect we want.
    # A skill present in EVERY role scores log(1) = 0 and contributes nothing,
    # which is correct: a universal skill discriminates between nothing.
    return {term: math.log(total_docs / df)
            for term, df in doc_frequency.items()}


def to_vector(skills, idf):
    """
    Build a sparse TF-IDF vector as {term: weight}.

    The briefing's formulas:
        TF  = (count of term t in document d) / (total terms in document d)
        IDF = log(total documents / documents containing term t)
        weight = TF * IDF

    TF is normalised by document length so a role described by 8 skills is not
    inherently weightier than one described by 5. (Cosine similarity would
    divide that constant out anyway, but the formula is implemented as stated
    rather than relying on a downstream cancellation.)

    Terms unknown to the catalogue carry no IDF weight and are dropped - they
    cannot contribute to a match against any role.
    """
    counts = {}
    for skill in skills:
        if skill in idf:
            counts[skill] = counts.get(skill, 0.0) + 1.0

    total_terms = len(skills)          # every term the document contains
    if total_terms == 0:
        return {}

    return {term: (count / total_terms) * idf[term]
            for term, count in counts.items()}


# ---------------------------------------------------------------------------
# STEP 2b: COSINE SIMILARITY
# ---------------------------------------------------------------------------

def cosine_similarity(vec_a, vec_b):
    """cos(A,B) = (A . B) / (||A|| * ||B||), returned in the range 0.0 - 1.0."""
    # Iterate the smaller vector; terms missing from either side contribute 0
    smaller, larger = (vec_a, vec_b) if len(vec_a) < len(vec_b) else (vec_b, vec_a)
    dot = sum(weight * larger.get(term, 0.0) for term, weight in smaller.items())

    magnitude_a = math.sqrt(sum(w * w for w in vec_a.values()))
    magnitude_b = math.sqrt(sum(w * w for w in vec_b.values()))

    if magnitude_a == 0.0 or magnitude_b == 0.0:
        return 0.0                       # the cold-start case: a zero vector

    return dot / (magnitude_a * magnitude_b)


# ---------------------------------------------------------------------------
# STEPS 2-4: SCORING -> SORTING -> FILTERING
# ---------------------------------------------------------------------------

def recommend(user_skills, roles, idf, top_n=TOP_N):
    user_vector = to_vector(user_skills, idf)

    # STEP 2: SCORING - loop every item, store its cosine score
    scored = []
    for role in roles:
        role_vector = to_vector(role["skills"], idf)
        score = cosine_similarity(user_vector, role_vector)
        matched = sorted(set(user_skills) & set(role["skills"]))
        scored.append({**role, "score": score, "matched": matched})

    # STEP 3: SORTING - descending by relevance
    scored.sort(key=lambda r: r["score"], reverse=True)

    # STEP 4: FILTERING - truncate to Top-N, drop zero-relevance matches
    return [r for r in scored if r["score"] > 0][:top_n]


# ---------------------------------------------------------------------------
# COLD START HANDLING
# ---------------------------------------------------------------------------

def trending_roles(roles, idf, top_n=TOP_N):
    """
    Trending fallback for a user cold start.

    A brand-new user has a zero vector, and any item vector times a zero vector
    is zero - the similarity math cannot run. Until there is a profile, fall
    back to "global popularity": the roles whose skills are the most broadly
    demanded across the catalogue.
    """
    ranked = []
    for role in roles:
        # Low average IDF = skills that are in demand across many roles
        demand = sum(1.0 / idf[s] for s in role["skills"] if s in idf)
        ranked.append((demand / max(len(role["skills"]), 1), role))

    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return [role for _, role in ranked[:top_n]]


# ---------------------------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------------------------

def display(results, user_skills, idf):
    print("\n" + "=" * 70)
    print("   YOUR TOP CAREER PATH MATCHES")
    print("=" * 70)

    known = [s for s in user_skills if s in idf]
    unknown = [s for s in user_skills if s not in idf]

    print(f"Your profile : {', '.join(user_skills)}")
    if unknown:
        print(f"Not in vocabulary (ignored): {', '.join(unknown)}")
    print("-" * 70)

    if not results:
        print("No role shares any skill with your profile.")
        print("Try one of the vocabulary skills listed in the menu.")
        return

    for rank, role in enumerate(results, start=1):
        percent = role["score"] * 100
        bar = "#" * int(percent / 4)
        print(f"\n{rank}. {role['role']}")
        print(f"   Cosine alignment : {role['score']:.3f}  ({percent:.1f}%)  {bar}")
        print(f"   Matched skills   : {', '.join(role['matched']) or '(weak/indirect match)'}")
        print(f"   Full skill set   : {', '.join(role['skills'])}")
        print(f"   Recommended stack: {role['tools']}")

        gaps = [s for s in role["skills"] if s not in known]
        if gaps:
            print(f"   Skills to learn  : {', '.join(gaps)}")

    print("\n" + "-" * 70)


def show_vocabulary(idf):
    terms = sorted(idf, key=lambda t: -idf[t])
    print(f"\nSkill vocabulary ({len(terms)} terms, most distinctive first):")
    for i, term in enumerate(terms, start=1):
        end = "\n" if i % 4 == 0 else ""
        print(f"  {term:<22}", end=end)
    if len(terms) % 4 != 0:
        print()


# ---------------------------------------------------------------------------
# STEP 1: INGESTION
# ---------------------------------------------------------------------------

def collect_skills(idf):
    """
    Onboarding survey: force the ingestion step so we never start cold.
    The specification requires a minimum of three skills for enough
    data density to produce an accurate match.
    """
    print(f"\nEnter at least {MIN_SKILLS} skills or interests, separated by commas.")
    print("Example: python, cloud computing, automation")
    print("Commands: 'vocab' to list known skills, 'trending' for popular roles, 'quit' to exit.")

    while True:
        try:
            raw = input("\nYour skills: ").strip()
        except (EOFError, KeyboardInterrupt):
            return None

        if raw.lower() in ("quit", "exit", "q"):
            return None
        if raw.lower() == "vocab":
            show_vocabulary(idf)
            continue
        if raw.lower() == "trending":
            return "TRENDING"

        skills = [normalise_skill(s) for s in raw.replace(";", ",").split(",") if s.strip()]
        skills = list(dict.fromkeys(skills))       # dedupe, keep order

        if len(skills) < MIN_SKILLS:
            print(f"  Only {len(skills)} skill(s) received. The engine needs at least "
                  f"{MIN_SKILLS} for a reliable match - please add more.")
            continue

        recognised = [s for s in skills if s in idf]
        if not recognised:
            # User cold start: nothing they typed exists in the vocabulary
            print("  None of those skills are in the catalogue vocabulary.")
            print("  Type 'vocab' to see the known skills, or 'trending' for popular roles.")
            continue

        return skills


# ---------------------------------------------------------------------------

def run_demo(roles, idf):
    print("\n" + "=" * 70)
    print("   DEMO: three sample profiles")
    print("=" * 70)

    samples = [
        ["python", "cloud computing", "automation"],
        ["javascript", "react", "css", "ui"],
        ["sql", "statistics", "data analysis"],
    ]

    for raw_skills in samples:
        skills = [normalise_skill(s) for s in raw_skills]
        print(f"\n>>> Input array: {raw_skills}")
        display(recommend(skills, roles, idf), skills, idf)


def main():
    print("=" * 70)
    print("   TECH STACK RECOMMENDER  |  DecodeLabs Project 3")
    print("=" * 70)

    roles = load_roles()
    idf = compute_idf(roles)

    print(f"Catalogue loaded: {len(roles)} job roles, {len(idf)} unique skills.")
    print("Engine: TF-IDF vector mapping + cosine similarity.")

    run_demo(roles, idf)

    print("\n" + "=" * 70)
    print("   INTERACTIVE MODE")
    print("=" * 70)

    while True:
        skills = collect_skills(idf)

        if skills is None:
            print("\nGoodbye - go build something.")
            break

        if skills == "TRENDING":
            print("\nCold-start fallback: most broadly in-demand roles right now.")
            for rank, role in enumerate(trending_roles(roles, idf), start=1):
                print(f"  {rank}. {role['role']:<32} {role['tools']}")
            continue

        display(recommend(skills, roles, idf), skills, idf)


if __name__ == "__main__":
    main()
