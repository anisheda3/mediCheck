"""The sidebar's "Try these" questions (shared by app.py and check_setup.py --warm)."""

EXAMPLES = [
    ("✅ success", "Dexamethasone decreases risk of postoperative bleeding."),
    ("✅ success", "Radioiodine treatment of non-toxic multinodular goitre reduces thyroid volume."),
    ("🔁 twin (SUPPORT)", "CX3CR1 on the Th2 cells promotes T cell survival"),
    ("🔁 twin (CONTRADICT)", "CX3CR1 on the Th2 cells impairs T cell survival"),
    ("❌ honest failure", "CRP is not predictive of postoperative mortality following Coronary Artery Bypass Graft (CABG) surgery."),
    ("🆕 new claim (model runs)", "Vitamin D supplementation reduces the risk of bone fractures in older adults."),
    ("🔎 search", "Find papers about pioglitazone and cancer risk"),
    ("📧 check + email", "Hypoglycemia increases the risk of dementia. Email the report to the editor."),
    ("🧠 memory", "Email that report to the editor."),
]

# the claims among them (pre-computed by `python check_setup.py --warm`, so their explanations are instant in a demo)
CLAIMS = [q for tag, q in EXAMPLES if tag[0] in "✅🔁❌🆕"] + ["Hypoglycemia increases the risk of dementia."]
