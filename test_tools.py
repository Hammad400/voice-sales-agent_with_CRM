"""Test the CRM functions directly (no LLM, no MCP). Run: python test_tools.py"""
import json

import crm_tools as t


def show(title, fn, *args, **kwargs):
    print(f"\n=== {title} ===")
    try:
        print(json.dumps(fn(*args, **kwargs), indent=2))
    except Exception as e:  # noqa: BLE001
        print("ERROR:", e)


show("New leads", t.get_new_leads, 5)
show("Follow-up leads", t.get_followup_leads, 7, 5)
show("High-value deals (>= 50000)", t.get_high_value_deals, 50000, 5)
show("Pipeline summary", t.get_pipeline_summary)
show("Sales summary (24h)", t.get_sales_summary, 24)
show("Find deals: 'Northwind'", t.find_deals, "Northwind")
show("Resolve stage: 'negotiation'", t.resolve_stage, "negotiation")

deals = t.find_deals("Northwind", 1)
if deals:
    show("Deal details", t.get_deal_details, deals[0]["id"])
