# Smart Travel Destination Recommendation System
# Run locally:  streamlit run app.py
# Needs travel_dataset.csv in the same folder as this file.

from pathlib import Path

import pandas as pd
import streamlit as st

DATA_PATH = Path(__file__).parent / "travel_dataset.csv"

# ---------------------------------------------------------------
# 1) Settings (all values the UI can send to the model)
# ---------------------------------------------------------------
BUDGET_OPTIONS = ["Low", "Medium", "High"]
DURATION_OPTIONS = {"3 days": 3, "1 week": 7, "2 weeks": 14, "1 month": 30}
WEATHER_OPTIONS = ["Hot", "Moderate", "Cold"]
ACTIVITY_OPTIONS = ["Beach", "Adventure", "History", "Nightlife",
                    "Nature", "Shopping", "Hiking"]
MONTH_OPTIONS = ["Any", "January", "February", "March", "April", "May", "June",
                 "July", "August", "September", "October", "November", "December"]
GROUP_OPTIONS = ["Any", "Solo", "Couple", "Family", "Group"]

BUDGET_LEVEL = {"low": 1, "medium": 2, "high": 3}
# Max total trip cost (USD) accepted for each budget level
TRIP_CAPS = {"low": 800, "medium": 2500, "high": 6000}
# Typical daily cost per budget level (used only as a tie-breaker)
TYPICAL_COST = {"low": 70, "medium": 175, "high": 425}
# Dataset climate -> weather option shown in the UI
WEATHER_MAP = {"Tropical": "hot", "Desert": "hot", "Temperate": "moderate",
               "Mediterranean": "moderate", "Cold": "cold"}
# UI activity -> feature column (vibe column, or a word searched in the activities text)
ACT_COLS = {"beach": "a_beach", "adventure": "a_adventure", "history": "a_historic",
            "nightlife": "a_nightlife", "nature": "a_nature",
            "shopping": "a_shopping", "hiking": "a_hiking"}

# Default importance of each factor (the sliders in the sidebar start here).
# Month and group only count when the user picks a month / group type.
DEFAULT_WEIGHTS = {"budget": 30, "activities": 30, "weather": 20,
                   "duration": 20, "month": 10, "group": 10}
WEIGHT_LABELS = {"budget": "Budget fit", "activities": "Activities",
                 "weather": "Weather", "duration": "Trip cost for duration",
                 "month": "Travel month", "group": "Group type"}
# factor -> column that holds its score (0 to 1) inside recommend()
SCORE_COLS = {"budget": "budget_s", "activities": "act_s", "weather": "weather_s",
              "duration": "duration_s", "month": "month_s", "group": "group_s"}

# One fixed, realistic climate per city (climate is a property of the city)
CITY_CLIMATE = {
    "Amsterdam, Netherlands": "Temperate", "Athens, Greece": "Mediterranean",
    "Auckland, New Zealand": "Temperate", "Bali, Indonesia": "Tropical",
    "Bangkok, Thailand": "Tropical", "Barcelona, Spain": "Mediterranean",
    "Budapest, Hungary": "Temperate", "Buenos Aires, Argentina": "Temperate",
    "Cairo, Egypt": "Desert", "Cape Town, South Africa": "Mediterranean",
    "Cartagena, Colombia": "Tropical", "Chefchaouen, Morocco": "Mediterranean",
    "Chicago, USA": "Cold", "Copenhagen, Denmark": "Temperate",
    "Cusco, Peru": "Temperate", "Dubrovnik, Croatia": "Mediterranean",
    "Edinburgh, Scotland": "Temperate", "Fiji, Fiji": "Tropical",
    "Gizeh, Egypt": "Desert", "Goa, India": "Tropical",
    "Hobart, Australia": "Temperate", "Hoi An, Vietnam": "Tropical",
    "Kathmandu, Nepal": "Temperate", "Kigali, Rwanda": "Temperate",
    "Kyoto, Japan": "Temperate", "Lima, Peru": "Temperate",
    "Lisbon, Portugal": "Mediterranean", "Los Angeles, USA": "Mediterranean",
    "Luang Prabang, Laos": "Tropical", "Malé, Maldives": "Tropical",
    "Marrakesh, Morocco": "Desert", "Medellín, Colombia": "Temperate",
    "Melbourne, Australia": "Temperate", "Mexico City, Mexico": "Temperate",
    "Miami, USA": "Tropical", "Montevideo, Uruguay": "Temperate",
    "Montreal, Canada": "Cold", "Nairobi, Kenya": "Temperate",
    "New York, USA": "Temperate", "Paris, France": "Temperate",
    "Perth, Australia": "Mediterranean", "Prague, Czechia": "Temperate",
    "Quebec City, Canada": "Cold", "Queenstown, New Zealand": "Temperate",
    "Quito, Ecuador": "Temperate", "Reykjavik, Iceland": "Cold",
    "Rio de Janeiro, Brazil": "Tropical", "Rome, Italy": "Mediterranean",
    "San Francisco, USA": "Mediterranean", "Santiago, Chile": "Mediterranean",
    "Seoul, South Korea": "Temperate", "Seychelles, Seychelles": "Tropical",
    "Siem Reap, Cambodia": "Tropical", "Singapore, Singapore": "Tropical",
    "Sydney, Australia": "Temperate", "Tahiti, French Polynesia": "Tropical",
    "Taipei, Taiwan": "Tropical", "Tulum, Mexico": "Tropical",
    "Vancouver, Canada": "Temperate", "Zanzibar City, Tanzania": "Tropical",
}


# ---------------------------------------------------------------
# 2) Data loading and preparation (same steps as the notebook)
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].str.strip()
    data["budget_level"] = data["budget"].map({"$": 1, "$$": 2, "$$$": 3})
    data["climate"] = data["name"].map(CITY_CLIMATE).fillna(data["climate"])
    data["weather"] = data["climate"].map(WEATHER_MAP)
    # "April, December, March" -> ["April", "December", "March"]
    data["months_list"] = data["best_months"].apply(
        lambda s: [m.strip() for m in str(s).split(",")])

    # Activity features: the vibe column + words searched in the activities text
    acts = pd.get_dummies(data["vibe"].str.lower(), prefix="a").astype(float)
    text = data["activities"].str.lower()
    acts["a_shopping"] = text.str.contains("shopping").astype(float)
    acts["a_hiking"] = text.str.contains("hiking").astype(float)
    for col in ACT_COLS.values():          # make sure every column exists
        if col not in acts:
            acts[col] = 0.0
    return data, acts


df, acts = load_data()


# ---------------------------------------------------------------
# 3) Recommendation model (Weighted Scoring)
# ---------------------------------------------------------------
def recommend(budget, duration, activities, weather,
              month="Any", group="Any", weights=None, top_n=5):
    """Return the top_n destinations as a DataFrame with a match percentage.

    weights: dict like DEFAULT_WEIGHTS (any positive numbers, they are
    normalised so the final score is always between 0 and 100).
    """
    bl = budget.lower()
    days = DURATION_OPTIONS[duration]
    w = dict(DEFAULT_WEIGHTS if weights is None else weights)
    if month == "Any":
        w["month"] = 0          # no month chosen -> this factor is ignored
    if group == "Any":
        w["group"] = 0          # no group chosen -> this factor is ignored
    total_w = sum(w.values()) or 1

    result = df.copy()

    # Budget: 1 if same level, 0.5 if one level away, otherwise 0
    diff = (result["budget_level"] - BUDGET_LEVEL[bl]).abs()
    result["budget_s"] = (1 - diff * 0.5).clip(lower=0)

    # Duration: total trip cost must stay under the cap of the chosen budget
    total_cost = result["typical_cost_per_day_usd"] * days
    result["duration_s"] = (TRIP_CAPS[bl] / total_cost).clip(upper=1)

    # Weather: exact match with the chosen weather
    result["weather_s"] = (result["weather"] == weather.lower()).astype(float)

    # Activities: 1 if any chosen activity matches this destination
    hit = pd.Series(False, index=result.index)
    for act in activities:
        hit |= acts[ACT_COLS[act.lower()]] == 1
    result["act_s"] = hit.astype(float)

    # Month: 1 if the chosen month is one of the destination's best months
    if month == "Any":
        result["month_s"] = 0.0
    else:
        result["month_s"] = result["months_list"].apply(
            lambda ms: float(month in ms))

    # Group: 1 if the row is made for the chosen group type
    if group == "Any":
        result["group_s"] = 0.0
    else:
        result["group_s"] = (result["group_size"] == group).astype(float)

    # Points = share of the 100 score each factor contributed
    for k, col in SCORE_COLS.items():
        result[f"pts_{k}"] = 100 * (w[k] / total_w) * result[col]
    result["match_pct"] = sum(result[f"pts_{k}"] for k in SCORE_COLS).round(1)

    # Tie-breaker: daily cost close to the typical cost of the chosen budget
    closeness = (1 - (result["typical_cost_per_day_usd"] - TYPICAL_COST[bl]).abs()
                 / TYPICAL_COST[bl]).clip(lower=0)
    result["rank_score"] = result["match_pct"] + 0.1 * closeness

    # The dataset has several rows per destination: keep the best one
    result = result.sort_values("rank_score", ascending=False).drop_duplicates("name")
    result["days"] = days
    result["trip_cost"] = result["typical_cost_per_day_usd"] * days
    result["matched"] = [
        [x for x in activities if acts.loc[i, ACT_COLS[x.lower()]] == 1]
        for i in result.index
    ]
    # Maximum points each factor could give (used by the breakdown bars)
    result.attrs["max_pts"] = {k: 100 * w[k] / total_w for k in SCORE_COLS}
    return result.head(top_n)


# ---------------------------------------------------------------
# 4) Export helpers (CSV always, PDF only if fpdf2 is installed)
# ---------------------------------------------------------------
def make_csv(results):
    cols = ["name", "match_pct", "climate", "vibe", "group_size", "best_months",
            "typical_cost_per_day_usd", "days", "trip_cost"]
    out = results[cols].copy()
    out.insert(0, "rank", range(1, len(out) + 1))
    for k in SCORE_COLS:
        out[f"pts_{k}"] = results[f"pts_{k}"].round(1).values
    # utf-8-sig so Excel shows names like "Malé" correctly
    return out.to_csv(index=False).encode("utf-8-sig")


def make_pdf(results, summary):
    from fpdf import FPDF            # pip install fpdf2

    def safe(text):                  # built-in PDF fonts only support latin-1
        return str(text).encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Top travel recommendations", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, safe(summary), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    for rank, (_, r) in enumerate(results.iterrows(), 1):
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, safe(f"{rank}. {r['name']} - {r['match_pct']:.0f}% match"),
                 new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(
            0, 5,
            safe(f"Estimated cost: ${int(r['trip_cost']):,} for {int(r['days'])} days "
                 f"(${int(r['typical_cost_per_day_usd'])}/day) | {r['climate']} climate\n"
                 f"Best months: {r['best_months']} | Best for: {r['group_size']}\n"
                 f"{r['description']}"),
            new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
    return bytes(pdf.output())


# ---------------------------------------------------------------
# 5) User interface
# ---------------------------------------------------------------
st.set_page_config(page_title="Smart Travel Recommender", page_icon="🌍")


def reset_weights():
    for k, v in DEFAULT_WEIGHTS.items():
        st.session_state[f"w_{k}"] = v


# Sidebar: the user decides how important each factor is
with st.sidebar:
    st.header("⚖️ Scoring weights")
    st.caption("How important is each factor? Values are converted to "
               "percentages automatically. Month and group only count "
               "when you choose one in the form.")
    weights = {
        k: st.slider(WEIGHT_LABELS[k], 0, 100, DEFAULT_WEIGHTS[k], 5, key=f"w_{k}")
        for k in DEFAULT_WEIGHTS
    }
    st.button("Reset weights", on_click=reset_weights)

st.title("🌍 Smart Travel Destination Recommender")
st.write("Tell us about your trip and we will suggest the destinations that fit you best.")

# Daily cost range of each budget level, taken from the dataset itself
ranges = df.groupby("budget_level")["typical_cost_per_day_usd"].agg(["min", "max"])
budget_help = " | ".join(
    f"{name}: ${int(ranges.loc[lvl, 'min'])}-{int(ranges.loc[lvl, 'max'])} per day"
    for name, lvl in zip(["Low", "Medium", "High"], [1, 2, 3])
)

with st.form("preferences"):
    c1, c2 = st.columns(2)
    budget = c1.selectbox("Budget", BUDGET_OPTIONS, index=1, help=budget_help)
    duration = c2.selectbox("Trip duration", list(DURATION_OPTIONS), index=1)
    weather = c1.selectbox("Preferred weather", WEATHER_OPTIONS, index=1,
                           help="Hot: tropical and desert. Moderate: temperate and "
                                "Mediterranean. Cold: cold climates.")
    activities = c2.multiselect("What do you love to do? (one or more)",
                                ACTIVITY_OPTIONS, default=["History"])
    month = c1.selectbox("Travel month", MONTH_OPTIONS, index=0,
                         help="Destinations where this month is one of the best "
                              "months get extra points. Choose Any to ignore it.")
    group = c2.selectbox("Who is travelling?", GROUP_OPTIONS, index=0,
                         help="Choose Any to ignore the group type.")
    submitted = st.form_submit_button("Find my destinations", type="primary")

if submitted:
    if not activities:
        st.session_state.pop("query", None)
        st.warning("Please choose at least one activity.")
    else:
        # Saved so the results stay on screen when a sidebar slider changes
        st.session_state["query"] = dict(
            budget=budget, duration=duration, activities=activities,
            weather=weather, month=month, group=group)

query = st.session_state.get("query")
if query:
    active = {k: weights[k] for k in weights
              if not (k == "month" and query["month"] == "Any")
              and not (k == "group" and query["group"] == "Any")}

    if sum(active.values()) == 0:
        st.warning("All weights are 0. Increase at least one slider in the sidebar.")
    else:
        results = recommend(**query, weights=weights)
        max_pts = results.attrs["max_pts"]

        summary = (f"{query['budget']} budget | {query['duration']} | "
                   f"{query['weather']} weather | {', '.join(query['activities'])}")
        if query["month"] != "Any":
            summary += f" | {query['month']}"
        if query["group"] != "Any":
            summary += f" | {query['group']}"

        st.subheader("Top recommendations")
        st.caption(summary)

        for rank, (_, r) in enumerate(results.iterrows(), 1):
            stars = round(r["match_pct"] / 20)
            with st.container(border=True):
                left, right = st.columns([3, 1])
                left.markdown(f"### {rank}. {r['name']}")
                parts = []
                if r["matched"]:
                    parts.append("Matches: " + ", ".join(r["matched"]))
                parts.append(f"{r['climate']} climate")
                left.caption(" | ".join(parts))
                right.markdown(f"**{r['match_pct']:.0f}% match**")
                right.markdown("★" * stars + "☆" * (5 - stars))
                st.progress(min(r["match_pct"] / 100, 1.0))
                st.markdown(
                    f"**Estimated trip cost:** about ${int(r['trip_cost']):,} "
                    f"for {int(r['days'])} days (${int(r['typical_cost_per_day_usd'])}/day)"
                )
                with st.expander("Why this score?"):
                    st.caption("Points earned by each factor out of the maximum "
                               "it could give with your weights.")
                    for k in active:
                        if max_pts[k] == 0:
                            continue
                        pts = r[f"pts_{k}"]
                        st.progress(
                            min(pts / max_pts[k], 1.0),
                            text=f"{WEIGHT_LABELS[k]}: {pts:.1f} / {max_pts[k]:.1f}")
                with st.expander("Details"):
                    st.write(r["description"])
                    st.write(f"**Trip style:** {r['vibe']}  |  **Best for:** {r['group_size']}")
                    st.write(f"**Best months:** {r['best_months']}")
                    st.write(f"**Things to do:** {r['activities']}")

        # Download buttons
        st.divider()
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download results (CSV)", make_csv(results),
                           file_name="top_destinations.csv", mime="text/csv")
        try:
            d2.download_button("⬇️ Download results (PDF)",
                               make_pdf(results, summary),
                               file_name="top_destinations.pdf",
                               mime="application/pdf")
        except ImportError:
            pass        # fpdf2 not installed -> only the CSV button is shown

with st.expander("How the recommendation score works"):
    st.write(
        "Every destination gets a score out of 100 built from budget fit, matching "
        "activities, weather, trip cost for your duration and, if you chose them, "
        "travel month and group type. The sidebar sliders control how much each "
        "factor counts (default: budget 30%, activities 30%, weather 20%, "
        "duration 20%). Destinations with the same score are ordered by how close "
        "their daily cost is to the typical cost of your budget."
    )
