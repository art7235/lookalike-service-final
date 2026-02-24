import pandas as pd
from typing import Dict

def validate_data(tables: Dict[str, pd.DataFrame], version: str) -> dict:
    checks_passed = 0
    checks_failed = 0
    failed_checks = []
    checks_total = 0

    def check(name: str, table: str, condition: bool, details: str = ""):
        nonlocal checks_passed, checks_failed, checks_total
        checks_total += 1
        if condition:
            checks_passed += 1
        else:
            checks_failed += 1
            failed_checks.append({"table": table, "check": name, "details": details})

    people = tables.get("people", pd.DataFrame())
    check("people_not_empty", "people", not people.empty, "Table is empty or missing")

    if not people.empty:
        null_users = people["user_id"].isnull().sum() if "user_id" in people.columns else len(people)
        check("people_user_id_not_null", "people", null_users == 0,
              f"{null_users} rows with null user_id")

        if "user_id" in people.columns:
            dupes = people["user_id"].duplicated().sum()
            check("people_user_id_unique", "people", dupes == 0,
                  f"{dupes} duplicate user_ids")

    tx = tables.get("transaction", pd.DataFrame())
    check("transaction_not_empty", "transaction", not tx.empty, "Table is empty or missing")

    if not tx.empty:
        null_tx_users = tx["user_id"].isnull().sum() if "user_id" in tx.columns else len(tx)
        check("transaction_user_id_not_null", "transaction", null_tx_users == 0,
              f"{null_tx_users} rows with null user_id")

        if "event_date" in tx.columns:
            bad_dates = pd.to_datetime(tx["event_date"], errors="coerce").isnull().sum()
            check("transaction_event_date_valid", "transaction", bad_dates == 0,
                  f"{bad_dates} invalid dates")

        if "amount_bucket" in tx.columns:
            allowed = {"<500", "500+", "1k+", "5k+", "10k+"}
            bad_amounts = (~tx["amount_bucket"].isin(allowed)).sum()
            check("transaction_amount_bucket_valid", "transaction", bad_amounts == 0,
                  f"{bad_amounts} invalid amount_bucket values")

    offers = tables.get("offer", pd.DataFrame())
    check("offer_not_empty", "offer", not offers.empty, "Table is empty or missing")

    if not offers.empty:
        null_offer_ids = offers["offer_id"].isnull().sum() if "offer_id" in offers.columns else len(offers)
        check("offer_id_not_null", "offer", null_offer_ids == 0,
              f"{null_offer_ids} rows with null offer_id")

        if "start_date" in offers.columns and "end_date" in offers.columns:
            start = pd.to_datetime(offers["start_date"], errors="coerce")
            end = pd.to_datetime(offers["end_date"], errors="coerce")
            bad_order = (start > end).sum()
            check("offer_dates_valid", "offer", bad_order == 0,
                  f"{bad_order} offers where start_date > end_date")

    merchants = tables.get("merchant", pd.DataFrame())
    check("merchant_not_empty", "merchant", not merchants.empty, "Table is empty or missing")

    activation = tables.get("offer_activation", pd.DataFrame())
    if not activation.empty and not offers.empty:
        if "offer_id" in activation.columns and "offer_id" in offers.columns:
            valid_offers = set(offers["offer_id"].unique())
            bad_refs = (~activation["offer_id"].isin(valid_offers)).sum()
            check("activation_offer_id_valid", "offer_activation", bad_refs == 0,
                  f"{bad_refs} activations with unknown offer_id")
    else:
        checks_total += 1
        checks_passed += 1

    if not people.empty and "user_id" in people.columns:
        user_count = people["user_id"].nunique()
        check("people_min_users", "people", user_count >= 10,
              f"Only {user_count} unique users (minimum 10)")

    if not tx.empty:
        check("transaction_min_rows", "transaction", len(tx) >= 10,
              f"Only {len(tx)} transactions (minimum 10)")

    if not tx.empty and "brand_dk" in tx.columns:
        null_brand = tx["brand_dk"].isnull().sum()
        check("transaction_brand_dk_not_null", "transaction", null_brand == 0,
              f"{null_brand} rows with null brand_dk")

    critical_checks = {"people_not_empty", "transaction_not_empty",
                       "people_user_id_not_null", "transaction_user_id_not_null"}
    failed_critical = {f["check"] for f in failed_checks} & critical_checks
    valid = len(failed_critical) == 0

    return {
        "version": version,
        "valid": valid,
        "checks_total": checks_total,
        "checks_passed": checks_passed,
        "checks_failed": checks_failed,
        "failed_checks": failed_checks
    }