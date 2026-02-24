import pandas as pd
import numpy as np

def build_features(data: dict) -> pd.DataFrame:
    people = data.get("people", pd.DataFrame())
    segments = data.get("segments", pd.DataFrame())
    transactions = data.get("transaction", pd.DataFrame())
    offer_activation = data.get("offer_activation", pd.DataFrame())
    offer_reward = data.get("offer_reward", pd.DataFrame())
    receipts = data.get("receipts", pd.DataFrame())
    financial = data.get("financial_account", pd.DataFrame())

    if people.empty:
        return pd.DataFrame()

    features = people[["user_id"]].copy()

    if "age_bucket" in people.columns:
        features = features.merge(
            people[["user_id", "age_bucket", "gender_cd"]],
            on="user_id", how="left"
        )
        features["gender_cd"] = (features["gender_cd"] == "M").astype(int)
        features["age_bucket"] = pd.to_numeric(features["age_bucket"], errors="coerce").fillna(30)
        features["age_bucket"] = (features["age_bucket"] // 10).astype(int)

    if not segments.empty and "user_id" in segments.columns:
        seg_cols = [c for c in ["user_id", "segment", "vip_status", "auto", "traveler", "entrepreneur"] if c in segments.columns]
        seg = segments[seg_cols].drop_duplicates("user_id")
        if "segment" in seg.columns:
            seg["region_type"] = seg["segment"].str[0].map(
                {"m": 3, "u": 2, "t": 1, "r": 0}
            ).fillna(1)
        if "vip_status" in seg.columns:
            vip_map = {"vip": 1, "not_vip": 0, "1": 1, "0": 0}
            seg["vip_status"] = seg["vip_status"].astype(str).str.lower().map(vip_map).fillna(0).astype(int)
        for col in ["auto", "traveler", "entrepreneur"]:
            if col in seg.columns:
                seg[col] = pd.to_numeric(seg[col], errors="coerce").fillna(0)
        features = features.merge(seg.drop(columns=["segment"], errors="ignore"), on="user_id", how="left")

    if not transactions.empty and "user_id" in transactions.columns:
        tx = transactions.copy()
        if "event_date" in tx.columns:
            tx["event_date"] = pd.to_datetime(tx["event_date"], errors="coerce")

        tx_agg = tx.groupby("user_id").agg(
            tx_count=("transaction_id", "count"),
            tx_unique_merchants=("merchant_id_tx", "nunique"),
        ).reset_index()

        if "online_transaction_flg" in tx.columns:
            online = tx.groupby("user_id")["online_transaction_flg"].apply(
                lambda x: (x == "Y").mean()
            ).reset_index()
            online.columns = ["user_id", "online_share"]
            tx_agg = tx_agg.merge(online, on="user_id", how="left")

        if "amount_bucket" in tx.columns:
            amount_map = {"<500": 0, "500+": 1, "1k+": 2, "5k+": 3, "10k+": 4}
            tx["amount_num"] = tx["amount_bucket"].map(amount_map).fillna(1)
            avg_amount = tx.groupby("user_id")["amount_num"].mean().reset_index()
            avg_amount.columns = ["user_id", "avg_amount_bucket"]
            tx_agg = tx_agg.merge(avg_amount, on="user_id", how="left")

        features = features.merge(tx_agg, on="user_id", how="left")

    if not offer_activation.empty and "user_id" in offer_activation.columns:
        act_agg = offer_activation.groupby("user_id").agg(
            activation_count=("offer_id", "count"),
            unique_offers_activated=("offer_id", "nunique")
        ).reset_index()
        features = features.merge(act_agg, on="user_id", how="left")

    if not offer_reward.empty and "user_id" in offer_reward.columns:
        rew_agg = offer_reward.groupby("user_id").agg(
            reward_count=("offer_id", "count"),
        ).reset_index()
        if "reward_amt" in offer_reward.columns:
            rew_amt = offer_reward.groupby("user_id")["reward_amt"].sum().reset_index()
            rew_amt.columns = ["user_id", "reward_amt_total"]
            rew_agg = rew_agg.merge(rew_amt, on="user_id", how="left")
        features = features.merge(rew_agg, on="user_id", how="left")

    if not receipts.empty and "user_id" in receipts.columns:
        rec_agg = receipts.groupby("user_id").agg(
            receipt_count=("items_count", "count"),
            avg_items_cost=("items_cost", "mean"),
            total_items=("items_count", "sum")
        ).reset_index()
        features = features.merge(rec_agg, on="user_id", how="left")

    if not financial.empty and "user_id" in financial.columns:
        fin_agg = financial.groupby("user_id").agg(
            account_count=("product_cd", "count"),
            active_accounts=("account_status_cd", lambda x: (x == "A").sum())
        ).reset_index()
        features = features.merge(fin_agg, on="user_id", how="left")

    features = features.fillna(0)
    return features