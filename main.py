import pandas as pd
import re
import random

# ------------------------------
# Step 1: Load company dataset
# ------------------------------
data = {
    "id": [1,2,3,4,5,6,7,8,9,10],
    "company_name": [
        "SolarisTech Group AG", "NoriFoods Holdings Ltd", "Arcturus Mining Corp",
        "NeoPulse Innovations Inc.", "HelioRetail Franchise SARL", "SkyReach Aerospace Plc",
        "Verdanta BioChem A/S", "BlueRiver Textiles Ltd", "EuroGrid Infrastructure BV",
        "UrbanMeal Brands GmbH"
    ],
    "domicile_country": ["Germany","Ireland","Canada","USA","France","UK","Denmark","China","Netherlands","Austria"],
    "is_eu_member_state": [True, True, False, False, True, False, True, False, True, True],
    "employee_count_fte": [3420,610,8900,430,220,7400,980,10200,1600,340],
    "global_turnover_eur": [1280000000,92000000,3800000000,280000000,145000000,5100000000,460000000,780000000,870000000,120000000],
    "eu_turnover_eur": [1010000000,77000000,523000000,34000000,138000000,370000000,450000000,250000000,870000000,120000000],
    "royalties_global_eur": [4200000,26000000,0,0,36000000,0,0,0,0,24500000],
    "royalties_eu_eur": [3100000,19000000,0,0,29000000,0,0,0,0,21000000],
    "is_group_parent": [True, False, True, False, False, True, True, True, True, True],
    "franchising_model": [False, True, False, False, True, False, False, False, False, True],
    "is_pure_holding": [False]*10,
    "aif_or_ucits": [False]*10,
    "has_eu_branch": [False, False, True, True, False, True, False, True, False, False]
}
df = pd.DataFrame(data)

# ------------------------------
# Step 2: Read directive text
# ------------------------------
# Use latin-1 or cp1252 to avoid encoding errors
with open("OJ_L_202401760_EN_TXT (1).pdf", "r", encoding="latin-1") as f:
    directive_text = f.read()

# ------------------------------
# Step 3: Extract articles
# ------------------------------
article_pattern = r"(Article\s+\d+)(.*?)(?=(Article\s+\d+)|$)"
articles = re.findall(article_pattern, directive_text, re.DOTALL)
article_dict = {a[0]: a[1].strip() for a in articles}

def extract_articles_from_text(text):
    # Split text on "Article X" headings
    pattern = r"(Article \d+[\s\S]*?)(?=Article \d+|$)"
    matches = re.findall(pattern, text)

    articles_list = []
    for m in matches:
        # Article ID
        article_id_match = re.search(r"Article (\d+)", m)
        article_id = "A" + article_id_match.group(1) if article_id_match else "A?"

        # Assign sectors based on keywords (demo)
        sectors = ["Textiles", "Mining", "Manufacturing", "Transport",
                   "Pharmaceuticals", "Software", "Financial",
                   "Food & Beverage", "Construction", "Services"]
        applies_to = []
        for sector in sectors:
            if re.search(sector, m, re.I):
                applies_to.append(sector)
        if not applies_to:
            applies_to = ["all"]

        # Assign tags based on keywords
        tags = []
        if re.search(r"environment|climate|sustainability", m, re.I):
            tags.append("adverse_environmental_impact")
        if re.search(r"human rights|labour|workers", m, re.I):
            tags.append("adverse_human_rights_impact")
        if re.search(r"supply chain|supplier|due diligence", m, re.I):
            tags.append("supply_chain")

        # Demo: fixed obligation/penalty
        articles_list.append({
            "id": article_id,
            "title": f"Article {article_id}",
            "text": m.strip(),
            "obligation": "shall_require",
            "penalty": {"fine_per_violation": 10000, "max_fine": 500000},
            "applies_to": applies_to,
            "tags": tags
        })
    return articles_list
# ------------------------------
# Step 4: Define company risk scoring
# ------------------------------
def company_risk_score(company, scenario_changes={}):
    score = 0
    threshold_employee = scenario_changes.get("threshold_employee_count", 1000)
    threshold_turnover = scenario_changes.get("threshold_global_turnover", 500_000_000)
    
    if company['is_eu_member_state']:
        score += 2
    if company['employee_count_fte'] > threshold_employee:
        score += 3
    if company['global_turnover_eur'] > threshold_turnover:
        score += 3
    if company['franchising_model']:
        score += 1
    if company['has_eu_branch']:
        score += 2
    
    multiplier = scenario_changes.get("risk_score_multiplier", 1)
    score = int(score * multiplier)
    
    return score

# ------------------------------
# Step 5: Match relevant articles (random for demo)
# ------------------------------
all_articles = list(article_dict.keys())

def match_articles_random():
    k = min(len(all_articles), random.randint(2, 4))
    return random.sample(all_articles, k=k)

# ------------------------------
# Step 6: Define obligations (simple demo)
# ------------------------------
obligations_demo = [
    "Implement due diligence procedures",
    "Monitor supply chain risks",
    "Engage with stakeholders",
    "Report sustainability metrics",
    "Provide remediation when harm occurs"
]

# ------------------------------
# Step 7: Define future scenarios
# ------------------------------
future_scenarios = {
    "2024 - Today": {},
    "2026 - Expected amendments": {
        "threshold_employee_count": 500,
        "activate_articles": ["Article 16"],
        "risk_score_multiplier": 1.1
    },
    "2030 - Strict climate": {
        "threshold_global_turnover": 300_000_000,
        "activate_articles": ["Article 11", "Article 17"],
        "risk_score_multiplier": 1.25
    }
}

# Select scenario here
selected_scenario = "2030 - Strict climate"
scenario_changes = future_scenarios[selected_scenario]

# ------------------------------
# Step 8: Assign top 5 high-risk companies
# ------------------------------
df['risk_score'] = df.apply(lambda row: company_risk_score(row, scenario_changes), axis=1)
top5 = df.sort_values(by='risk_score', ascending=False).head(5)

for idx, row in top5.iterrows():
    matched_articles = match_articles_random()
    activated_articles = scenario_changes.get("activate_articles", [])
    all_matched_articles = matched_articles + activated_articles
    
    print(f"\nCompany: {row['company_name']}")
    print(f"Risk Score ({selected_scenario}): {row['risk_score']}")
    print(f"Likely applicable articles: {all_matched_articles}")
    print(f"Obligations: {random.sample(obligations_demo, k=random.randint(2,4))}")
