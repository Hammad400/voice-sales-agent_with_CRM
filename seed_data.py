"""Create demo companies, contacts and deals in HubSpot.

Safe to re-run: every record is looked up first (by name / email / deal name)
and only created if it does not exist yet. HubSpot's search index can lag by a
few seconds, so wait a little before re-running.
"""
from hubspot_client import (
    CONTACT_TO_COMPANY, DEAL_TO_COMPANY, DEAL_TO_CONTACT,
    assoc, create_object, find_one, get_deal_stages, get_pipeline_id,
)

COMPANIES = [
    ("Northwind Traders", "northwind-demo.com"),
    ("Bluepeak Logistics", "bluepeak-demo.com"),
    ("Orbit Retail Group", "orbitretail-demo.com"),
    ("Cedar Health Supplies", "cedarhealth-demo.com"),
    ("Apex Auto Parts", "apexauto-demo.com"),
    ("Lumen Education", "lumenedu-demo.com"),
    ("Harbor Foods", "harborfoods-demo.com"),
    ("Zenith Textiles", "zenithtex-demo.com"),
]

PEOPLE = [
    ("Ayesha", "Khan"), ("Daniel", "Reed"), ("Sara", "Malik"), ("Omar", "Farooq"),
    ("Emily", "Clark"), ("Bilal", "Ahmed"), ("Hina", "Shah"), ("Lucas", "Martin"),
    ("Fatima", "Noor"), ("Ryan", "Cooper"), ("Zainab", "Ali"), ("Henry", "Walsh"),
]

LIFECYCLE = ["lead", "lead", "lead", "marketingqualifiedlead", "salesqualifiedlead", "opportunity"]

# (deal name, amount, stage position in your pipeline: 0 = first stage ... 5 = Closed Won)
DEALS = [
    ("Northwind - Annual Supply", 85000, 3),
    ("Bluepeak - Fleet Software", 42000, 2),
    ("Orbit Retail - POS Rollout", 120000, 4),
    ("Cedar Health - Equipment", 27500, 1),
    ("Apex Auto - Parts Contract", 64000, 3),
    ("Lumen Education - Licenses", 18000, 0),
    ("Harbor Foods - Distribution", 53000, 2),
    ("Zenith Textiles - ERP Setup", 97000, 1),
    ("Northwind - Add-on Services", 12000, 0),
    ("Orbit Retail - Support Plan", 22000, 5),
]


def get_or_create(object_type, match_prop, match_value, properties, associations=None):
    existing = find_one(object_type, match_prop, match_value)
    if existing:
        return existing["id"], False
    created = create_object(object_type, properties, associations)
    return created["id"], True


def main():
    stages = get_deal_stages()
    pipeline_id = get_pipeline_id()
    print("Stages:", [s["label"] for s in stages])

    company_ids = []
    for name, domain in COMPANIES:
        cid, new = get_or_create("companies", "name", name, {"name": name, "domain": domain})
        company_ids.append(cid)
        print(("created" if new else "exists "), "company:", name, cid)

    contact_ids = []
    for i, (first, last) in enumerate(PEOPLE):
        idx = i % len(COMPANIES)
        slug = COMPANIES[idx][0].split()[0].lower()
        email = f"{first.lower()}.{last.lower()}.{slug}@example.com"
        try:
            kid, new = get_or_create(
                "contacts", "email", email,
                {"firstname": first, "lastname": last, "email": email,
                 "lifecyclestage": LIFECYCLE[i % len(LIFECYCLE)]},
                [assoc(company_ids[idx], CONTACT_TO_COMPANY)],
            )
            print(("created" if new else "exists "), "contact:", first, last, kid)
        except RuntimeError as e:
            print("FAILED contact", first, last, "->", e)
            kid = None
        contact_ids.append(kid)

    for i, (name, amount, pos) in enumerate(DEALS):
        stage = stages[min(pos, len(stages) - 1)]
        idx = i % len(COMPANIES)
        links = [assoc(company_ids[idx], DEAL_TO_COMPANY)]
        if idx < len(contact_ids) and contact_ids[idx]:
            links.append(assoc(contact_ids[idx], DEAL_TO_CONTACT))
        try:
            did, new = get_or_create(
                "deals", "dealname", name,
                {"dealname": name, "amount": str(amount), "pipeline": pipeline_id,
                 "dealstage": stage["id"]},
                links,
            )
            print(("created" if new else "exists "), "deal:", name, "->", stage["label"], did)
        except RuntimeError as e:
            print("FAILED deal", name, "->", e)

    print("Done. Check Contacts, Companies and Deals in HubSpot.")


if __name__ == "__main__":
    main()
