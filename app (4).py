# Smart Travel Destination Recommendation System
# Run locally:  streamlit run app.py
# Needs travel_dataset.csv in the same folder as this file.
# Optional: put a picture called aurora.jpg next to this file and it becomes the background.

import base64
from pathlib import Path

import pandas as pd
import streamlit as st

data_path = Path(__file__).parent / "travel_dataset.csv"

# has to be the first streamlit command in the script
st.set_page_config(page_title="Smart Travel Recommender", page_icon="🌍")

# ---------------------------------------------------------------
# 1) Settings
# ---------------------------------------------------------------
budget_options = ["Low", "Medium", "High"]
duration_options = {"3 days": 3, "1 week": 7, "2 weeks": 14, "1 month": 30}
weather_options = ["Hot", "Moderate", "Cold"]
activity_options = ["Beach", "Adventure", "History", "Nightlife",
                    "Nature", "Shopping", "Hiking"]
month_options = ["Any", "January", "February", "March", "April", "May", "June",
                 "July", "August", "September", "October", "November", "December"]
group_options = ["Any", "Solo", "Couple", "Family", "Group"]

budget_to_level = {"low": 1, "medium": 2, "high": 3}

# max total trip cost (USD) we accept for each budget level
trip_caps = {"low": 800, "medium": 2500, "high": 6000}

# typical daily cost of each budget level (only used to break ties)
typical_cost = {"low": 70, "medium": 175, "high": 425}

# climate in the dataset -> weather option in the form
weather_map = {"Tropical": "hot", "Desert": "hot", "Temperate": "moderate",
               "Mediterranean": "moderate", "Cold": "cold"}

# activity in the form -> feature column (vibe column or a word in the activities text)
activity_cols = {"beach": "a_beach", "adventure": "a_adventure", "history": "a_historic",
                 "nightlife": "a_nightlife", "nature": "a_nature",
                 "shopping": "a_shopping", "hiking": "a_hiking"}

# How much each factor counts. These are fixed, the user can't change them.
# Month and group only count when the user actually picks a month / group.
factor_weights = {"budget": 30, "activities": 30, "weather": 20,
                  "duration": 20, "month": 10, "group": 10}
factor_labels = {"budget": "Budget fit", "activities": "Activities",
                 "weather": "Weather", "duration": "Trip cost for duration",
                 "month": "Travel month", "group": "Group type"}

# factor -> column that holds its score (0 to 1) inside recommend()
score_columns = {"budget": "budget_s", "activities": "act_s", "weather": "weather_s",
                 "duration": "duration_s", "month": "month_s", "group": "group_s"}

# One fixed, realistic climate per city (climate belongs to the city)
city_climate = {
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
# 2) Loading and preparing the data (same steps as the notebook)
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv(data_path)

    # remove extra spaces from every text column
    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].str.strip()

    data["budget_level"] = data["budget"].map({"$": 1, "$$": 2, "$$$": 3})
    data["climate"] = data["name"].map(city_climate).fillna(data["climate"])
    data["weather"] = data["climate"].map(weather_map)

    # "April, December, March" -> ["April", "December", "March"]
    data["months_list"] = data["best_months"].apply(
        lambda text: [m.strip() for m in str(text).split(",")])

    # activity features: the vibe column + words we look for in the activities text
    acts = pd.get_dummies(data["vibe"].str.lower(), prefix="a").astype(float)
    text = data["activities"].str.lower()
    acts["a_shopping"] = text.str.contains("shopping").astype(float)
    acts["a_hiking"] = text.str.contains("hiking").astype(float)

    # make sure every activity column exists, even if no row has it
    for col in activity_cols.values():
        if col not in acts:
            acts[col] = 0.0
    return data, acts


df, acts = load_data()

# ---------------------------------------------------------------
# 3) Recommendation model (weighted scoring)
# ---------------------------------------------------------------
def recommend(budget, duration, activities, weather,
              month="Any", group="Any", top_n=5):
    """Return the top_n destinations as a DataFrame with a match percentage."""
    budget_key = budget.lower()
    days = duration_options[duration]

    weights = dict(factor_weights)
    if month == "Any":
        weights["month"] = 0        # no month chosen, so this factor is ignored
    if group == "Any":
        weights["group"] = 0        # no group chosen, so this factor is ignored
    total_weight = sum(weights.values())

    result = df.copy()

    # Budget: 1 if same level, 0.5 if one level away, otherwise 0
    gap = (result["budget_level"] - budget_to_level[budget_key]).abs()
    result["budget_s"] = (1 - gap * 0.5).clip(lower=0)

    # Duration: the total trip cost must stay under the cap of the chosen budget
    total_cost = result["typical_cost_per_day_usd"] * days
    result["duration_s"] = (trip_caps[budget_key] / total_cost).clip(upper=1)

    # Weather: exact match with the chosen weather
    result["weather_s"] = (result["weather"] == weather.lower()).astype(float)

    # Activities: 1 if at least one chosen activity matches this destination
    matches_any = pd.Series(False, index=result.index)
    for activity in activities:
        matches_any |= acts[activity_cols[activity.lower()]] == 1
    result["act_s"] = matches_any.astype(float)

    # Month: 1 if the chosen month is one of the destination's best months
    if month == "Any":
        result["month_s"] = 0.0
    else:
        result["month_s"] = result["months_list"].apply(
            lambda months: float(month in months))

    # Group: 1 if the row is made for the chosen group type
    if group == "Any":
        result["group_s"] = 0.0
    else:
        result["group_s"] = (result["group_size"] == group).astype(float)

    # Points = the share of the 100 score that each factor gave
    for factor, col in score_columns.items():
        result[f"pts_{factor}"] = 100 * (weights[factor] / total_weight) * result[col]
    result["match_pct"] = sum(result[f"pts_{f}"] for f in score_columns).round(1)

    # Tie-breaker: daily cost close to the typical cost of the chosen budget
    closeness = (1 - (result["typical_cost_per_day_usd"] - typical_cost[budget_key]).abs()
                 / typical_cost[budget_key]).clip(lower=0)
    result["rank_score"] = result["match_pct"] + 0.1 * closeness

    # the dataset has several rows per destination, so keep only the best one
    result = result.sort_values("rank_score", ascending=False).drop_duplicates("name")
    result["days"] = days
    result["trip_cost"] = result["typical_cost_per_day_usd"] * days
    result["matched"] = [
        [a for a in activities if acts.loc[i, activity_cols[a.lower()]] == 1]
        for i in result.index
    ]

    # the most points each factor could give (used by the "Why this score?" bars)
    result.attrs["max_pts"] = {f: 100 * weights[f] / total_weight for f in score_columns}
    return result.head(top_n)

# ---------------------------------------------------------------
# 4) Export helpers (CSV always, PDF only if fpdf2 is installed)
# ---------------------------------------------------------------
def make_csv(results):
    cols = ["name", "match_pct", "climate", "vibe", "group_size", "best_months",
            "typical_cost_per_day_usd", "days", "trip_cost"]
    out = results[cols].copy()
    out.insert(0, "rank", range(1, len(out) + 1))
    for factor in score_columns:
        out[f"pts_{factor}"] = results[f"pts_{factor}"].round(1).values
    # utf-8-sig so Excel shows names like "Malé" correctly
    return out.to_csv(index=False).encode("utf-8-sig")


def make_pdf(results, summary):
    from fpdf import FPDF            # pip install fpdf2

    def safe(text):                  # the built-in PDF fonts only support latin-1
        return str(text).encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Top travel recommendations", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, safe(summary), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    for rank, (_, row) in enumerate(results.iterrows(), 1):
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, safe(f"{rank}. {row['name']} - {row['match_pct']:.0f}% match"),
                 new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(
            0, 5,
            safe(f"Estimated cost: ${int(row['trip_cost']):,} for {int(row['days'])} days "
                 f"(${int(row['typical_cost_per_day_usd'])}/day) | {row['climate']} climate\n"
                 f"Best months: {row['best_months']} | Best for: {row['group_size']}\n"
                 f"{row['description']}"),
            new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
    return bytes(pdf.output())

# ---------------------------------------------------------------
# 5) Aurora sky background and colours
# ---------------------------------------------------------------
def add_aurora_background():
    folder = Path(__file__).parent
    picture = next((p for p in folder.glob("aurora.*")
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")), None)

    if picture is not None:
        # your own picture, with a dark layer on top so the text stays readable
        kind = picture.suffix.lower().strip(".").replace("jpg", "jpeg")
        encoded = base64.b64encode(picture.read_bytes()).decode()
        sky = f"""
            background-image: linear-gradient(rgba(4, 8, 24, 0.55), rgba(4, 8, 24, 0.55)),
                              url("data:image/{kind};base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        """
    else:
        # no picture found: draw stars + three soft aurora glows on a dark night sky
        sky = """
            background-image:
                radial-gradient(1.5px 1.5px at 40px 60px, rgba(255, 255, 255, 0.9), transparent),
                radial-gradient(1px 1px at 130px 150px, rgba(255, 255, 255, 0.7), transparent),
                radial-gradient(ellipse 70% 38% at 20% 14%, rgba(40, 255, 170, 0.38), transparent 70%),
                radial-gradient(ellipse 60% 34% at 78% 22%, rgba(130, 100, 255, 0.36), transparent 70%),
                radial-gradient(ellipse 55% 28% at 48% 6%, rgba(0, 205, 255, 0.28), transparent 70%),
                linear-gradient(180deg, #040714 0%, #09122b 55%, #0a1a2c 100%);
            background-size: 220px 220px, 170px 170px, 150% 150%, 150% 150%, 150% 150%, 100% 100%;
            background-attachment: fixed;
            animation: aurora_drift 24s ease-in-out infinite alternate;
        """

    css = """
    <style>
    .stApp { __SKY__ }
    @keyframes aurora_drift {
        from { background-position: 0 0, 0 0, 0% 0%, 100% 0%, 40% 0%, 0 0; }
        to   { background-position: 0 0, 0 0, 35% 25%, 60% 12%, 15% 18%, 0 0; }
    }
    @media (prefers-reduced-motion: reduce) { .stApp { animation: none; } }

    header[data-testid="stHeader"] { background: transparent; }

    /* text */
    .stApp, .stApp p, .stApp label, .stApp li { color: #e9f6ff; }
    .stApp h1, .stApp h2, .stApp h3 { color: #f4fcff; }
    .stApp h1 { text-shadow: 0 0 24px rgba(70, 230, 176, 0.45); }
    .stApp [data-testid="stCaptionContainer"] { color: #a8c3da; }

    /* glass cards, form and expanders */
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stForm"],
    div[data-testid="stExpander"] {
        background: rgba(7, 14, 36, 0.58);
        border: 1px solid rgba(120, 255, 220, 0.22);
        border-radius: 14px;
        backdrop-filter: blur(10px);
    }
    div[data-testid="stExpander"] { background: rgba(7, 14, 36, 0.35); }

    /* inputs */
    div[data-baseweb="select"] > div {
        background: rgba(8, 18, 44, 0.75);
        border-color: rgba(120, 255, 220, 0.28);
        color: #e9f6ff;
    }
    span[data-baseweb="tag"] { background: #2fbf9b; color: #04121a; }

    /* progress bars and buttons */
    div[data-testid="stProgress"] div[role="progressbar"] > div > div {
        background-image: linear-gradient(90deg, #46e6b0, #8a7dff);
    }
    .stFormSubmitButton button, .stDownloadButton button {
        background: linear-gradient(90deg, #2fbf9b, #6b6bff);
        color: #ffffff;
        border: none;
    }
    </style>
    """
    st.markdown(css.replace("__SKY__", sky), unsafe_allow_html=True)


add_aurora_background()

# ---------------------------------------------------------------
# 6) User interface
# ---------------------------------------------------------------
st.title("🌍 Smart Travel Destination Recommender")
st.write("Tell us about your trip and we will suggest the destinations that fit you best.")

# daily cost range of each budget level, taken from the dataset itself
cost_ranges = df.groupby("budget_level")["typical_cost_per_day_usd"].agg(["min", "max"])
budget_help = " | ".join(
    f"{name}: ${int(cost_ranges.loc[level, 'min'])}-{int(cost_ranges.loc[level, 'max'])} per day"
    for name, level in zip(["Low", "Medium", "High"], [1, 2, 3])
)

with st.form("preferences"):
    col1, col2 = st.columns(2)
    budget = col1.selectbox("Budget", budget_options, index=1, help=budget_help)
    duration = col2.selectbox("Trip duration", list(duration_options), index=1)
    weather = col1.selectbox("Preferred weather", weather_options, index=1,
                             help="Hot: tropical and desert. Moderate: temperate and "
                                  "Mediterranean. Cold: cold climates.")
    activities = col2.multiselect("What do you love to do? (one or more)",
                                  activity_options, default=["History"])
    month = col1.selectbox("Travel month", month_options, index=0,
                           help="Destinations where this month is one of the best "
                                "months get extra points. Choose Any to ignore it.")
    group = col2.selectbox("Who is travelling?", group_options, index=0,
                           help="Choose Any to ignore the group type.")
    submitted = st.form_submit_button("Find my destinations", type="primary")

if submitted:
    if not activities:
        st.session_state.pop("query", None)
        st.warning("Please choose at least one activity.")
    else:
        # saved so the results stay on screen when the page reruns (for example on download)
        st.session_state["query"] = dict(
            budget=budget, duration=duration, activities=activities,
            weather=weather, month=month, group=group)

query = st.session_state.get("query")
if query:
    results = recommend(**query)
    max_pts = results.attrs["max_pts"]

    summary = (f"{query['budget']} budget | {query['duration']} | "
               f"{query['weather']} weather | {', '.join(query['activities'])}")
    if query["month"] != "Any":
        summary += f" | {query['month']}"
    if query["group"] != "Any":
        summary += f" | {query['group']}"

    st.subheader("Top recommendations")
    st.caption(summary)

    for rank, (_, row) in enumerate(results.iterrows(), 1):
        stars = round(row["match_pct"] / 20)
        with st.container(border=True):
            left, right = st.columns([3, 1])
            left.markdown(f"### {rank}. {row['name']}")
            info = []
            if row["matched"]:
                info.append("Matches: " + ", ".join(row["matched"]))
            info.append(f"{row['climate']} climate")
            left.caption(" | ".join(info))
            right.markdown(f"**{row['match_pct']:.0f}% match**")
            right.markdown("★" * stars + "☆" * (5 - stars))
            st.progress(min(row["match_pct"] / 100, 1.0))
            st.markdown(
                f"**Estimated trip cost:** about ${int(row['trip_cost']):,} "
                f"for {int(row['days'])} days (${int(row['typical_cost_per_day_usd'])}/day)"
            )
            with st.expander("Why this score?"):
                st.caption("Points earned by each factor out of the maximum it can give.")
                for factor in factor_weights:
                    if max_pts[factor] == 0:        # month / group that were not chosen
                        continue
                    points = row[f"pts_{factor}"]
                    st.progress(
                        min(points / max_pts[factor], 1.0),
                        text=f"{factor_labels[factor]}: {points:.1f} / {max_pts[factor]:.1f}")
            with st.expander("Details"):
                st.write(row["description"])
                st.write(f"**Trip style:** {row['vibe']}  |  **Best for:** {row['group_size']}")
                st.write(f"**Best months:** {row['best_months']}")
                st.write(f"**Things to do:** {row['activities']}")

    # download buttons
    st.divider()
    dl1, dl2 = st.columns(2)
    dl1.download_button("⬇️ Download results (CSV)", make_csv(results),
                        file_name="top_destinations.csv", mime="text/csv")
    try:
        dl2.download_button("⬇️ Download results (PDF)",
                            make_pdf(results, summary),
                            file_name="top_destinations.pdf",
                            mime="application/pdf")
    except ImportError:
        pass        # fpdf2 is not installed, so only the CSV button is shown

with st.expander("How the recommendation score works"):
    st.write(
        "Every destination gets a score out of 100 built from budget fit (30%), "
        "matching activities (30%), weather (20%) and trip cost for your duration (20%). "
        "If you choose a travel month or a group type, they join the score with 10% each "
        "and the other factors shrink a little so the total stays 100. "
        "Destinations with the same score are ordered by how close their daily cost "
        "is to the typical cost of your budget."
    )
