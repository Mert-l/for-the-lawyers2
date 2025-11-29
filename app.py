from flask import Flask, render_template, request
import pandas as pd
import random

app = Flask(__name__)

# ----------------------------------------------------
# 1. CLIMATE RISK CATEGORIES
# ----------------------------------------------------
HIGH_RISK_COUNTRIES = [
    "India", "Bangladesh", "Pakistan", "Philippines", "Vietnam",
    "Thailand", "Indonesia", "Brazil", "South Africa", "Nigeria",
    "Kenya", "China"
]

MEDIUM_RISK_COUNTRIES = [
    "Spain", "Italy", "Turkey", "Mexico", "Argentina", "Chile",
    "Japan", "South Korea"
]

LOW_RISK_COUNTRIES = [
    "Germany", "France", "Netherlands", "Austria", "Denmark",
    "Ireland", "UK", "USA", "Canada"
]

# ----------------------------------------------------
# 2. SUPPLIER LIST FOR EACH COMPANY
# ----------------------------------------------------
suppliers_data = {
    "SolarisTech Group AG": [
        {"name": "GreenSteel Ltd", "country": "India"},
        {"name": "Bavaria Parts GmbH", "country": "Germany"}
    ],
    "NoriFoods Holdings Ltd": [
        {"name": "AgriSun Co", "country": "Brazil"},
        {"name": "EuroPack BV", "country": "Netherlands"}
    ],
    "Arcturus Mining Corp": [
        {"name": "MetalWorks CN", "country": "China"},
        {"name": "DeepRock Ltd", "country": "South Africa"}
    ],
    "NeoPulse Innovations Inc.": [
        {"name": "ChipCore USA", "country": "USA"},
        {"name": "AsiaSemicon", "country": "Vietnam"}
    ],
    "HelioRetail Franchise SARL": [
        {"name": "TextilPro MX", "country": "Mexico"},
        {"name": "Pack&Carry FR", "country": "France"}
    ],
    "SkyReach Aerospace Plc": [
        {"name": "RotorTech JP", "country": "Japan"},
        {"name": "EuroMach NL", "country": "Netherlands"}
    ],
    "Verdanta BioChem A/S": [
        {"name": "ChemAsia VN", "country": "Vietnam"},
        {"name": "NordicSupply DK", "country": "Denmark"}
    ],
    "BlueRiver Textiles Ltd": [
        {"name": "CottonWorld PK", "country": "Pakistan"},
        {"name": "StitchCo CN", "country": "China"}
    ],
    "EuroGrid Infrastructure BV": [
        {"name": "SteelWorks AT", "country": "Austria"},
        {"name": "CableTech PH", "country": "Philippines"}
    ],
    "UrbanMeal Brands GmbH": [
        {"name": "AgriFoods NG", "country": "Nigeria"},
        {"name": "FreshPack DE", "country": "Germany"}
    ],
}

# ----------------------------------------------------
# 3. Company dataset
# ----------------------------------------------------
data = {
    "company_name": list(suppliers_data.keys()),
    "domicile_country": ["Germany","Ireland","Canada","USA","France","UK","Denmark","China","Netherlands","Austria"],
    "is_eu_member_state": [True, True, False, False, True, False, True, False, True, True],
    "employee_count_fte": [3420,610,8900,430,220,7400,980,10200,1600,340],
    "global_turnover_eur": [1280000000,92000000,3800000000,280000000,145000000,5100000000,460000000,780000000,870000000,120000000],
    "franchising_model": [False, True, False, False, True, False, False, False, False, True],
    "has_eu_branch": [False, False, True, True, False, True, False, True, False, False]
}
df = pd.DataFrame(data)

# ----------------------------------------------------
# 4. Supplier risk scoring
# ----------------------------------------------------
def supplier_risk(company_name):
    suppliers = suppliers_data.get(company_name, [])
    high_risk = [s for s in suppliers if s["country"] in HIGH_RISK_COUNTRIES]
    med_risk = [s for s in suppliers if s["country"] in MEDIUM_RISK_COUNTRIES]

    score = len(high_risk) * 2 + len(med_risk) * 1
    return score, suppliers, high_risk

# ----------------------------------------------------
# 5. Company scoring
# ----------------------------------------------------
def company_risk_score(company, scenario='A'):
    score = 0
    if company['is_eu_member_state']:
        score += 2
    if company['employee_count_fte'] > 1000:
        score += 3
    if company['global_turnover_eur'] > 500_000_000:
        score += 3
    if company['franchising_model']:
        score += 1
    if company['has_eu_branch']:
        score += 2

    supplier_score, _, _ = supplier_risk(company['company_name'])
    score += supplier_score

    if scenario == 'B':
        score += 1
    elif scenario == 'C':
        score += 2

    return score

# ----------------------------------------------------
# 6. Article + obligation simulation
# ----------------------------------------------------
all_articles = [
    "Article 8", "Article 9", "Article 10", "Article 11",
    "Article 12", "Article 13", "Article 14", "Article 15"
]

obligations_map = {
    "Article 8": [
        "Identify and assess adverse impacts",
        "Map operations of the company, subsidiaries, and business partners",
        "Assess severity and likelihood of adverse impacts",
        "Use independent reports and notifications for assessment"
    ],
    "Article 9": [
        "Prevent, cease or minimize adverse impacts",
        "Prioritize adverse impacts by severity and likelihood",
        "Address most severe impacts first",
        "Plan mitigation for less severe impacts"
    ],
    "Article 10": [
        "Develop prevention and corrective action plans",
        "Develop and implement a prevention action plan",
        "Seek contractual assurances from direct business partners",
        "Invest in operational adjustments to mitigate risks",
        "Provide support and training to SMEs in supply chain",
        "Collaborate with other entities to prevent adverse impacts"
    ],
    "Article 11": [
        "Mitigation of climate change",
        "Develop corrective action plans to bring impacts to an end",
        "Provide financial or non-financial support to affected partners",
        "Monitor effectiveness of corrective actions",
        "Engage stakeholders on mitigation measures",
        "Temporarily suspend or terminate business relationships if impacts persist"
    ],
    "Article 12": [
        "Provide remediation for actual adverse impacts",
        "Influence business partners to comply with remediation",
        "Document and report remediation measures to authorities"
    ],
    "Article 13": [
        "Engage meaningfully with stakeholders",
        "Provide relevant information to stakeholders",
        "Allow stakeholders to request additional information",
        "Consult stakeholders during development of prevention and corrective plans",
        "Monitor stakeholder engagement outcomes"
    ],
    "Article 14": [
        "Establish complaint notification mechanism"
    ],
    "Article 15": [
        "Monitor effectiveness with indicators"
    ]
}


# ----------------------------------------------------
# 7. Routes
# ----------------------------------------------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/result', methods=['GET', 'POST'])
def result():
    if request.method == 'POST':
        scenario = request.form.get('scenario', 'A')
        uploaded_file = request.files.get('document')
    else:
        scenario = request.args.get('scenario', 'A')

    df['risk_score'] = df.apply(lambda x: company_risk_score(x, scenario), axis=1)
    top_companies = df.sort_values(by='risk_score', ascending=False).head(5).copy()

    results = []

    for _, row in top_companies.iterrows():
        supplier_score, all_suppliers, high_risk_suppliers = supplier_risk(row["company_name"])

        # Whole-company obligations
        selected_articles = random.sample(all_articles, k=random.randint(2, 4))
        obligations = []
        for art in selected_articles:
            obligations.extend(obligations_map[art])

        # ---- NEW: supplier-level detail ----
        supplier_details = {}
        for s in all_suppliers:
            art_sel = random.sample(all_articles, k=random.randint(1, 3))
            ob_list = []
            for a in art_sel:
                ob_list.extend(obligations_map[a])

            supplier_details[s["name"]] = {
                "articles": art_sel,
                "obligations": ob_list
            }

        results.append({
            "company_name": row["company_name"],
            "risk_score": row["risk_score"],
            "articles": selected_articles,
            "obligations": obligations,
            "suppliers": all_suppliers,
            "high_risk_suppliers": high_risk_suppliers,
            "supplier_details": supplier_details
        })

    return render_template(
        'result.html',
        scenario=scenario,
        top_companies=results
    )


if __name__ == '__main__':
    app.run(debug=True)
