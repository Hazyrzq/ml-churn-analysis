import os, io, warnings, time, threading
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

load_dotenv()

# --- 1. inisialisasi app & cors ---
app = FastAPI(title="ChurnShield API - Visions Project", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. load semua alat tempur ---
try:
    model = joblib.load('model_churn_final.pkl')
    scaler = joblib.load('scaler.pkl')
    kmeans = joblib.load('kmeans.pkl')
    model_columns = joblib.load('model_columns.pkl')
    print("✅ sukses load semua model pkl!")
except Exception as e:
    print(f"❌ gagal load pkl: {e}")

# --- 3. fungsi anti-bocor ---
def filter_masa_depan(df_transaksi, kolom_tanggal, df_churn_date):
    df_temp = df_transaksi.merge(df_churn_date, on='customer_id', how='left')
    df_temp[kolom_tanggal] = pd.to_datetime(df_temp[kolom_tanggal], format='mixed', errors='coerce', dayfirst=True)
    df_temp['unsubscribed_date'] = pd.to_datetime(df_temp['unsubscribed_date'], format='mixed', errors='coerce', dayfirst=True)
    kondisi_valid = (df_temp[kolom_tanggal] <= df_temp['unsubscribed_date']) | (df_temp['unsubscribed_date'].isna())
    return df_temp[kondisi_valid].copy()

# --- 4. fungsi hitung severity ---
def hitung_severity(row):
    skor = 0
    if row['priority'] in ['High', 'Critical']: skor += 3
    elif row['priority'] == 'Medium': skor += 2
    else: skor += 1
    if row['status'] == 'Open': skor += 2
    return skor

# --- 5. root ---
@app.get("/")
async def root():
    return {
        "message": "selamat datang di churnshield api - visions project!",
        "status": "aktif",
        "docs_url": "/docs"
    }

# --- 6. endpoint ML utama ---
@app.post("/predict-batch")
async def predict_batch(
    file_accounts: UploadFile = File(...),
    file_usage: UploadFile = File(...),
    file_billing: UploadFile = File(...),
    file_tickets: UploadFile = File(...),
    file_nps: UploadFile = File(...)
):
    try:
        df_accounts = pd.read_csv(io.BytesIO(await file_accounts.read()))
        df_usage    = pd.read_csv(io.BytesIO(await file_usage.read()))
        df_billing  = pd.read_csv(io.BytesIO(await file_billing.read()))
        df_tickets  = pd.read_csv(io.BytesIO(await file_tickets.read()))
        df_nps      = pd.read_csv(io.BytesIO(await file_nps.read()))

        df_accounts['plan_type']     = df_accounts['plan_type'].astype(str).str.strip().str.lower()
        df_accounts['contract_type'] = df_accounts['contract_type'].astype(str).str.strip()
        df_accounts['churn']         = df_accounts['unsubscribed_date'].notna().astype(int)

        df_churn_date = df_accounts[['customer_id', 'unsubscribed_date']]

        df_usage_v   = filter_masa_depan(df_usage,   'last_login_date', df_churn_date)
        df_tickets_v = filter_masa_depan(df_tickets, 'created_date',    df_churn_date)
        df_billing_v = filter_masa_depan(df_billing, 'payment_date',    df_churn_date)
        df_nps_v     = filter_masa_depan(df_nps,     'survey_date',     df_churn_date)

        df_billing_v['billing_date'] = pd.to_datetime(df_billing_v['billing_date'], format='mixed', dayfirst=True, errors='coerce')
        df_billing_v['payment_date'] = pd.to_datetime(df_billing_v['payment_date'], format='mixed', dayfirst=True, errors='coerce')
        df_billing_v['delay_hari']   = (df_billing_v['payment_date'] - df_billing_v['billing_date']).dt.days

        df_pay = df_billing_v[df_billing_v['record_type'] == 'payment'].groupby('customer_id').agg(
            total_payment_value=('payment_value', 'sum'),
            avg_payment_delay=('delay_hari', 'mean')
        ).reset_index()

        df_dun = df_billing_v[df_billing_v['record_type'] == 'dunning'].groupby('customer_id').size().reset_index(name='total_dunning')

        df_usage_agg = df_usage_v.groupby('customer_id').agg(
            avg_usage_hrs=('monthly_usage_hrs', 'mean'),
            avg_feature_adoption=('feature_adoption_pct', 'mean'),
            last_login=('last_login_date', 'max')
        ).reset_index()

        df_nps_agg = df_nps_v.groupby('customer_id').agg(avg_nps_score=('nps_score', 'mean')).reset_index()

        if not df_tickets_v.empty:
            df_tickets_v['sev_score'] = df_tickets_v.apply(hitung_severity, axis=1)
            df_tkt_agg = df_tickets_v.groupby('customer_id').agg(
                total_tickets=('ticket_id', 'count'),
                avg_severity=('sev_score', 'mean'),
                severe_tkt_count=('sev_score', lambda x: (x >= 4).sum())
            ).reset_index()
            df_tkt_agg['severe_ticket_ratio'] = df_tkt_agg['severe_tkt_count'] / df_tkt_agg['total_tickets'].replace(0, 1)
        else:
            df_tkt_agg = pd.DataFrame(columns=['customer_id', 'total_tickets', 'avg_severity', 'severe_ticket_ratio'])

        df_master = df_accounts.copy()
        df_master = (df_master
                     .merge(df_usage_agg, on='customer_id', how='left')
                     .merge(df_tkt_agg,   on='customer_id', how='left')
                     .merge(df_nps_agg,   on='customer_id', how='left')
                     .merge(df_pay,       on='customer_id', how='left')
                     .merge(df_dun,       on='customer_id', how='left'))

        df_master['subscription_date'] = pd.to_datetime(df_master['subscription_date'], format='mixed', dayfirst=True, errors='coerce')
        df_master['unsubscribed_date'] = pd.to_datetime(df_master['unsubscribed_date'], format='mixed', dayfirst=True, errors='coerce')
        df_master['last_login']        = pd.to_datetime(df_master['last_login'],        format='mixed', dayfirst=True, errors='coerce')

        tanggal_acuan            = pd.to_datetime('2024-12-31')
        df_master['end_date']    = df_master['unsubscribed_date'].fillna(tanggal_acuan)
        df_master['tenure_months']    = ((df_master['end_date'] - df_master['subscription_date']).dt.days / 30).round(1)
        df_master['days_since_login'] = (df_master['end_date'] - df_master['last_login']).dt.days
        df_master['usage_per_user']   = df_master['avg_usage_hrs'] / df_master['total_users'].replace(0, 1)

        cols_fill_zero = ['total_tickets', 'total_dunning', 'avg_payment_delay', 'total_payment_value', 'avg_severity', 'severe_ticket_ratio']
        for c in cols_fill_zero:
            if c in df_master.columns:
                df_master[c] = df_master[c].fillna(0.0)

        cols_fill_median = ['avg_nps_score', 'avg_usage_hrs', 'avg_feature_adoption', 'usage_per_user', 'days_since_login']
        for c in cols_fill_median:
            if c in df_master.columns and not df_master[c].isna().all():
                df_master[c] = df_master[c].fillna(df_master[c].median())
            else:
                df_master[c] = df_master[c].fillna(0.0)

        def get_cust_type(row):
            if row.get('total_tickets', 0) == 0: return 'loyal_quiet'
            if row.get('avg_severity', 0) >= 4 or row.get('severe_ticket_ratio', 0) > 0.5: return 'problematic'
            if row.get('avg_severity', 0) >= 3 or row.get('severe_ticket_ratio', 0) > 0.3: return 'at_risk'
            return 'satisfied'

        df_master['customer_type'] = df_master.apply(get_cust_type, axis=1)

        df_model_input = df_master.drop(columns=['customer_id', 'subscription_date', 'unsubscribed_date', 'last_login', 'end_date', 'churn'], errors='ignore')
        df_model_input = pd.get_dummies(df_model_input, columns=['plan_type', 'contract_type', 'customer_type'], drop_first=True)

        for col in df_model_input.select_dtypes(include=['bool']).columns:
            df_model_input[col] = df_model_input[col].astype(int)

        for col in model_columns:
            if col not in df_model_input.columns:
                df_model_input[col] = 0
        df_model_input = df_model_input[model_columns]

        X_scaled = scaler.transform(df_model_input)
        df_scaled = pd.DataFrame(X_scaled, columns=model_columns)
        df_scaled['customer_segment'] = kmeans.predict(df_scaled)

        probs = model.predict_proba(df_scaled)[:, 1]
        df_master['churn_score'] = (probs * 100).round(1)
        df_master['risk_level']  = df_master['churn_score'].apply(lambda x: 'High' if x >= 70 else ('Medium' if x >= 30 else 'Low'))

        df_master['plan_type']     = df_master['plan_type'].astype(str).str.title()
        df_master['contract_type'] = df_master['contract_type'].astype(str).str.title()
        df_master['customer_type'] = df_master['customer_type'].astype(str).str.replace('_', ' ').str.title()
        df_master['mrr']           = (df_master['total_payment_value'] / df_master['tenure_months'].replace(0, 1)).round(2)

        output_cols = [
            'customer_id', 'plan_type', 'contract_type', 'customer_type', 'tenure_months',
            'total_payment_value', 'mrr', 'total_dunning', 'avg_payment_delay', 'days_since_login',
            'avg_nps_score', 'total_tickets', 'avg_severity', 'severe_ticket_ratio',
            'avg_usage_hrs', 'usage_per_user', 'avg_feature_adoption',
            'churn', 'churn_score', 'risk_level'
        ]
        valid_cols = [c for c in output_cols if c in df_master.columns]

        # simpan ke memori dan disk lokal (untuk persistensi lintas restart)
        global _df
        _df = df_master[valid_cols].copy()
        if "risk_level" in _df.columns:
            _df["risk_level"] = _df["risk_level"].astype(str).str.capitalize()
        _df = _df.fillna(0)
        try:
            _df.to_csv(CSV_PATH, index=False)
            print(f"[Local] {len(_df)} pelanggan disimpan ke {CSV_PATH}")
        except Exception as e:
            print(f"[Local] gagal simpan CSV: {e}")

        output = io.StringIO()
        df_master[valid_cols].to_csv(output, index=False)

        # simpan ke Supabase tabel customers (jika dikonfigurasi)
        sb_url = os.getenv("SUPABASE_URL", "")
        sb_key = os.getenv("SUPABASE_KEY", "")
        if sb_url and sb_key:
            try:
                records = []
                for _, row in df_master[valid_cols].iterrows():
                    records.append({
                        "customer_id":          str(row["customer_id"]),
                        "plan_type":            str(row.get("plan_type", "")),
                        "contract_type":        str(row.get("contract_type", "")),
                        "customer_type":        str(row.get("customer_type", "")),
                        "tenure_months":        float(row.get("tenure_months", 0)),
                        "total_payment_value":  float(row.get("total_payment_value", 0)),
                        "mrr":                  float(row.get("mrr", 0)),
                        "total_dunning":        int(row.get("total_dunning", 0)),
                        "avg_payment_delay":    float(row.get("avg_payment_delay", 0)),
                        "days_since_login":     int(row.get("days_since_login", 0)),
                        "avg_nps_score":        float(row.get("avg_nps_score", 0)),
                        "total_tickets":        int(row.get("total_tickets", 0)),
                        "avg_severity":         float(row.get("avg_severity", 0)),
                        "severe_ticket_ratio":  float(row.get("severe_ticket_ratio", 0)),
                        "avg_usage_hrs":        float(row.get("avg_usage_hrs", 0)),
                        "usage_per_user":       float(row.get("usage_per_user", 0)),
                        "avg_feature_adoption": float(row.get("avg_feature_adoption", 0)),
                        "churn_actual":         bool(row.get("churn", False)),
                        "churn_score":          float(row.get("churn_score", 0)),
                        "risk_level":           str(row.get("risk_level", "Low")),
                    })
                hdrs = {
                    "apikey": sb_key,
                    "Authorization": "Bearer " + sb_key,
                    "Content-Type": "application/json",
                    "Prefer": "resolution=merge-duplicates,return=minimal",
                }
                for i in range(0, len(records), 500):
                    r = requests.post(
                        sb_url.rstrip("/") + "/rest/v1/customers",
                        headers=hdrs,
                        json=records[i:i+500],
                        timeout=60,
                    )
                    if r.status_code not in (200, 201):
                        print(f"[Supabase] upsert batch {i//500+1} gagal HTTP {r.status_code}: {r.text[:200]}")
                print(f"[Supabase] {len(records)} pelanggan disimpan ke tabel customers")
            except Exception as e:
                print(f"[Supabase] gagal simpan: {e}")

        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=churn_prediction_results.csv"}
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =======================================================
# --- CHATBOT & LLM SECTION ---
# =======================================================

GROQ_URL   = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"
CSV_PATH   = "churn_prediction_results.csv"
OUTPUT_CSV = "churnshield_complete_output.csv"

SYSTEM_PROMPT = (
    "Kamu adalah ChurnShield AI, sistem analisis retensi pelanggan SaaS LapisAI. "
    "Berikan rekomendasi retensi naratif dalam 3 paragraf: "
    "Paragraf 1: kondisi pelanggan, "
    "Paragraf 2: akar masalah dan kebutuhan, "
    "Paragraf 3: tindakan konkret. "
    "Gunakan Bahasa Indonesia profesional. Jangan gunakan bullet point."
)

CHAT_SYSTEM_PROMPT = (
    "Kamu adalah ChurnShield AI, asisten analisis retensi pelanggan SaaS LapisAI. "
    "Jawab pertanyaan pengguna berdasarkan DATA AKTUAL yang diberikan. "
    "Jika ditanya tentang data (siapa, berapa, mana), jawab LANGSUNG dan RINGKAS dengan menyebut Customer ID. "
    "Jika ditanya tentang strategi atau analisis, berikan penjelasan profesional dalam Bahasa Indonesia. "
    "Selalu gunakan data yang tersedia, bukan pengetahuan umum."
)

_df = None
_retensi_progress = {"running": False, "done": 0, "total": 0, "status": "idle"}


def get_supabase():
    url = os.getenv("SUPABASE_URL", "")
    key = os.getenv("SUPABASE_KEY", "")
    if not url or not key:
        return None
    return {"url": url.rstrip("/"), "key": key}


def _sb_headers(cfg):
    return {
        "apikey": cfg["key"],
        "Authorization": "Bearer " + cfg["key"],
        "Content-Type": "application/json",
    }


def _load_from_supabase():
    cfg = get_supabase()
    if cfg is None:
        return None
    try:
        rows, offset, limit = [], 0, 1000
        while True:
            r = requests.get(
                cfg["url"] + "/rest/v1/customers",
                headers={**_sb_headers(cfg), "Range-Unit": "items", "Range": f"{offset}-{offset+limit-1}"},
                params={"select": "*"},
                timeout=30,
            )
            if r.status_code not in (200, 206):
                print(f"[Supabase] HTTP {r.status_code}: {r.text[:200]}")
                return None
            data = r.json()
            rows.extend(data)
            if len(data) < limit:
                break
            offset += limit
        return pd.DataFrame(rows) if rows else None
    except Exception as e:
        print(f"[Supabase] error: {e}")
        return None


def load_data():
    df = _load_from_supabase()
    if df is None:
        try:
            df = pd.read_csv(CSV_PATH)
        except FileNotFoundError:
            return None
    if "risk_level" in df.columns:
        df["risk_level"] = df["risk_level"].astype(str).str.capitalize()
    return df.fillna(0)


def get_df():
    global _df
    if _df is None:
        _df = load_data()
        if _df is None:
            raise HTTPException(status_code=503, detail="Data tidak tersedia. Jalankan /predict-batch dulu.")
    return _df


def _buat_notifikasi(df_high: pd.DataFrame):
    cfg = get_supabase()
    if cfg is None:
        return
    try:
        customer_ids = df_high["customer_id"].tolist()
        hdrs = _sb_headers(cfg)
        requests.delete(
            cfg["url"] + "/rest/v1/notifikasi",
            headers=hdrs,
            params={"customer_id": "in.(" + ",".join(str(x) for x in customer_ids) + ")", "dibaca": "eq.false"},
            timeout=30,
        )
        records = [
            {
                "customer_id": row["customer_id"],
                "pesan": (
                    f"High Risk — {row['customer_id']} | "
                    f"Score: {round(float(row['churn_score']), 1)} | "
                    f"{row.get('kategori_tindakan', 'Perlu tindakan segera')}"
                ),
                "tipe": "warning",
                "dibaca": False,
            }
            for _, row in df_high.iterrows()
        ]
        for i in range(0, len(records), 500):
            requests.post(
                cfg["url"] + "/rest/v1/notifikasi",
                headers=hdrs,
                json=records[i:i+500],
                timeout=30,
            )
    except Exception as e:
        print(f"[notifikasi] error: {e}")


def chat_llm(messages, max_tokens=500):
    api_key = os.getenv("GROQ_API_KEY", "")
    try:
        r = requests.post(
            GROQ_URL,
            headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
            json={"model": GROQ_MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0.7},
            timeout=60,
        )
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"].strip()
        if r.status_code == 429:
            return "Error: Rate limit Groq. Tunggu 1 menit lalu coba lagi."
        return "Error: " + str(r.status_code)
    except requests.exceptions.Timeout:
        return "Timeout, coba lagi"
    except Exception as e:
        return "Error: " + str(e)


def _get_api_keys():
    return [v for k in ["GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3", "GROQ_API_KEY_4", "GROQ_API_KEY_5"]
            if (v := os.getenv(k, ""))]


def chat_llm_batch(messages, max_tokens=700, _idx=[0]):
    keys = _get_api_keys()
    if not keys:
        return "Error: tidak ada GROQ_API_KEY di .env"
    for attempt in range(len(keys) * 3):
        key = keys[_idx[0] % len(keys)]
        try:
            r = requests.post(
                GROQ_URL,
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                json={"model": GROQ_MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0.7},
                timeout=60,
            )
            if r.status_code == 200:
                _idx[0] += 1
                return r.json()["choices"][0]["message"]["content"].strip()
            if r.status_code == 429:
                _idx[0] += 1
                if attempt >= len(keys) - 1:
                    time.sleep(65)
                continue
            return "Error: " + str(r.status_code)
        except requests.exceptions.Timeout:
            time.sleep(10)
            continue
        except Exception as e:
            return "Error: " + str(e)
    return "Error: semua key kena rate limit"


def test_groq():
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        return False
    try:
        r = requests.post(
            GROQ_URL,
            headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
            json={"model": GROQ_MODEL, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 5},
            timeout=15,
        )
        return r.status_code == 200
    except Exception:
        return False


def context_pelanggan(row):
    return (
        "Data pelanggan:\n"
        "- ID             : " + str(row["customer_id"]) + "\n"
        "- Plan           : " + str(row["plan_type"]) + "\n"
        "- Contract       : " + str(row.get("contract_type", "-")) + "\n"
        "- Tipe Pelanggan : " + str(row.get("customer_type", "-")) + "\n"
        "- Tenure         : " + str(round(float(row["tenure_months"]), 1)) + " bulan\n"
        "- MRR            : Rp " + str(round(float(row.get("mrr", 0)), 2)) + "\n"
        "- Total Payment  : Rp " + str(round(float(row.get("total_payment_value", 0)), 2)) + "\n"
        "- Churn Score    : " + str(round(float(row["churn_score"]), 1)) + "/100\n"
        "- Risk Level     : " + str(row["risk_level"]) + "\n"
        "- Dunning        : " + str(int(float(row.get("total_dunning", 0)))) + " kali\n"
        "- Avg Delay Bayar: " + str(round(float(row.get("avg_payment_delay", 0)), 1)) + " hari\n"
        "- Last Login     : " + str(int(float(row["days_since_login"]))) + " hari lalu\n"
        "- NPS Score      : " + str(round(float(row["avg_nps_score"]), 1)) + "/10\n"
        "- Total Tickets  : " + str(int(float(row.get("total_tickets", 0)))) + "\n"
        "- Avg Severity   : " + str(round(float(row.get("avg_severity", 0)), 2)) + "\n"
        "- Severe Ratio   : " + str(round(float(row.get("severe_ticket_ratio", 0)) * 100, 1)) + "%\n"
        "- Usage          : " + str(round(float(row["avg_usage_hrs"]), 1)) + " jam/bulan\n"
        "- Feature Adopt  : " + str(round(float(row["avg_feature_adoption"]), 1)) + "%\n"
    )


def build_prompt_naratif(row):
    kondisi = []

    if float(row.get("total_dunning", 0)) >= 3:
        kondisi.append(str(int(float(row["total_dunning"]))) + " kali gagal bayar yang mengindikasikan kesulitan finansial serius")
    elif float(row.get("total_dunning", 0)) >= 1:
        kondisi.append("pernah gagal bayar " + str(int(float(row["total_dunning"]))) + " kali")

    if float(row.get("avg_payment_delay", 0)) > 5:
        kondisi.append("rata-rata keterlambatan bayar " + str(round(float(row["avg_payment_delay"]), 1)) + " hari")

    if float(row["days_since_login"]) >= 60:
        kondisi.append("tidak login selama " + str(int(float(row["days_since_login"]))) + " hari")
    elif float(row["days_since_login"]) >= 30:
        kondisi.append("tidak login " + str(int(float(row["days_since_login"]))) + " hari")

    nps = float(row["avg_nps_score"])
    if nps <= 3:
        kondisi.append("NPS sangat rendah " + str(round(nps, 1)) + "/10")
    elif nps <= 6:
        kondisi.append("NPS rendah " + str(round(nps, 1)) + "/10")
    elif nps >= 9:
        kondisi.append("NPS tinggi " + str(round(nps, 1)) + "/10")

    if float(row["avg_usage_hrs"]) < 10:
        kondisi.append("penggunaan sangat rendah " + str(round(float(row["avg_usage_hrs"]), 1)) + " jam/bulan")
    elif float(row["avg_usage_hrs"]) > 100:
        kondisi.append("pengguna aktif " + str(round(float(row["avg_usage_hrs"]), 1)) + " jam/bulan")

    if float(row["avg_feature_adoption"]) < 30:
        kondisi.append("adopsi fitur hanya " + str(round(float(row["avg_feature_adoption"]), 1)) + "%")

    ct = str(row.get("customer_type", "")).lower()
    if "problematic" in ct:
        kondisi.append("tipe pelanggan problematic — tiket komplain berulang dan severity tinggi")
    elif "at_risk" in ct or "at risk" in ct:
        kondisi.append("tipe pelanggan at-risk — ada indikasi ketidakpuasan dari tiket support")

    if float(row.get("severe_ticket_ratio", 0)) > 0.3:
        kondisi.append(str(round(float(row["severe_ticket_ratio"]) * 100, 0)) + "% tiket berstatus parah")

    kondisi_str = "; ".join(kondisi) if kondisi else "kondisi perlu dipantau"

    if row["risk_level"] == "High":
        urgensi = "SANGAT TINGGI dan membutuhkan penanganan SEGERA hari ini"
        fokus   = "Fokus pada penanganan darurat."
    elif row["risk_level"] == "Medium":
        urgensi = "SEDANG dan perlu ditangani dalam 1-2 minggu"
        fokus   = "Fokus pada peningkatan engagement dan pencegahan."
    else:
        urgensi = "RENDAH dan pelanggan dalam kondisi relatif baik"
        fokus   = "Fokus pada mempertahankan loyalitas."

    return (
        "Buatkan analisis retensi dalam 3 paragraf mengalir tanpa label atau header apapun:\n\n"
        "Paragraf pertama jelaskan kondisi pelanggan " + str(row["customer_id"]) +
        " plan " + str(row["plan_type"]) +
        " tenure " + str(round(float(row["tenure_months"]), 1)) + " bulan, churn score " +
        str(round(float(row["churn_score"]), 1)) + "/100, risiko " + urgensi +
        ", kondisi: " + kondisi_str + ".\n\n"
        "Paragraf kedua jelaskan akar masalah dan kebutuhan pelanggan. " + fokus + "\n\n"
        "Paragraf ketiga berikan 3 tindakan konkret: siapa melakukan, kapan, bagaimana.\n\n"
        "Data:\n" + context_pelanggan(row) +
        "\nTulis dalam Bahasa Indonesia profesional. "
        "JANGAN tulis label seperti 'Paragraf 1', 'Kondisi:', atau header apapun. "
        "Langsung tulis isi paragrafnya saja."
    )


def kategorisasi(rekomendasi):
    teks = rekomendasi.lower()
    if any(w in teks for w in ["telepon", "hubungi", "panggil"]):
        return "Hubungi Langsung"
    elif any(w in teks for w in ["email", "kirim pesan", "whatsapp"]):
        return "Email/Pesan"
    elif any(w in teks for w in ["diskon", "promo", "penawaran", "gratis"]):
        return "Penawaran Diskon"
    elif any(w in teks for w in ["training", "onboarding", "demo", "tutorial"]):
        return "Training/Demo"
    elif any(w in teks for w in ["tiket", "support", "selesaikan", "eskalasi"]):
        return "Eskalasi Support"
    elif any(w in teks for w in ["kontrak", "perpanjang", "renewal"]):
        return "Renewal Kontrak"
    elif any(w in teks for w in ["reward", "loyalitas", "apresiasi"]):
        return "Loyalty Program"
    else:
        return "Monitoring"


class ChatRequest(BaseModel):
    message: str
    customer_id: Optional[str] = None

class ChatResponse(BaseModel):
    reply: str
    customer_id: Optional[str] = None


@app.get("/health")
def health():
    return {
        "groq_api":        "ok" if test_groq() else "down — cek GROQ_API_KEY",
        "ml_model":        "loaded" if model is not None else "not found",
        "data_loaded":     _df is not None,
        "total_pelanggan": len(_df) if _df is not None else 0,
    }


@app.get("/statistik")
def statistik():
    df = get_df()
    return {
        "total":           len(df),
        "high_risk":       int((df["risk_level"] == "High").sum()),
        "medium_risk":     int((df["risk_level"] == "Medium").sum()),
        "low_risk":        int((df["risk_level"] == "Low").sum()),
        "avg_churn_score": round(float(df["churn_score"].mean()), 1),
        "avg_nps":         round(float(df["avg_nps_score"].mean()), 1),
    }


@app.post("/reload")
def reload_data():
    global _df
    _df = load_data()
    return {"status": "ok", "total_pelanggan": len(_df) if _df is not None else 0}


@app.get("/pelanggan")
def list_pelanggan(risk: Optional[str] = None, limit: int = 20):
    df = get_df()
    if risk:
        df = df[df["risk_level"] == risk.capitalize()]
    return df.sort_values("churn_score", ascending=False).head(limit).to_dict(orient="records")


@app.get("/pelanggan/{customer_id}")
def get_pelanggan(customer_id: str):
    df = get_df()
    result = df[df["customer_id"].str.upper() == customer_id.upper()]
    if result.empty:
        raise HTTPException(status_code=404, detail=f"Pelanggan '{customer_id}' tidak ditemukan")
    return result.iloc[0].to_dict()


@app.post("/rekomendasi/{customer_id}")
def get_rekomendasi(customer_id: str):
    df = get_df()
    result = df[df["customer_id"].str.upper() == customer_id.upper()]
    if result.empty:
        raise HTTPException(status_code=404, detail=f"Pelanggan '{customer_id}' tidak ditemukan")
    row = result.iloc[0]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": build_prompt_naratif(row)},
    ]
    rekomendasi = chat_llm(messages, max_tokens=700)
    prioritas   = "URGENT" if row["risk_level"] == "High" else "NORMAL" if row["risk_level"] == "Medium" else "LOW"
    return {
        "customer_id":       row["customer_id"],
        "risk_level":        row["risk_level"],
        "churn_score":       round(float(row["churn_score"]), 1),
        "kategori_tindakan": kategorisasi(rekomendasi),
        "prioritas":         prioritas,
        "rekomendasi":       rekomendasi,
    }


@app.post("/analisis/{customer_id}")
def get_analisis(customer_id: str):
    df = get_df()
    result = df[df["customer_id"].str.upper() == customer_id.upper()]
    if result.empty:
        raise HTTPException(status_code=404, detail=f"Pelanggan '{customer_id}' tidak ditemukan")
    row = result.iloc[0]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": "Context: " + context_pelanggan(row)},
        {"role": "user",   "content": (
            "Berikan analisis mendalam dalam 2 paragraf: "
            "Paragraf 1: apa yang terjadi dan mengapa mengkhawatirkan. "
            "Paragraf 2: prediksi jika tidak ada tindakan dalam 30 hari."
        )},
    ]
    return {
        "customer_id": row["customer_id"],
        "risk_level":  row["risk_level"],
        "churn_score": round(float(row["churn_score"]), 1),
        "analisis":    chat_llm(messages, max_tokens=500),
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    df = get_df()
    messages = [{"role": "system", "content": CHAT_SYSTEM_PROMPT}]

    top5 = df[df["risk_level"] == "High"].nlargest(5, "churn_score")
    ctx = (
        f"DATA AKTUAL DATASET ({len(df)} pelanggan):\n"
        f"- High risk  : {int((df['risk_level'] == 'High').sum())} pelanggan\n"
        f"- Medium risk: {int((df['risk_level'] == 'Medium').sum())} pelanggan\n"
        f"- Low risk   : {int((df['risk_level'] == 'Low').sum())} pelanggan\n"
        f"- Avg churn score: {round(float(df['churn_score'].mean()), 1)}/100\n\n"
        "TOP 5 PELANGGAN RISIKO TERTINGGI:\n"
    )
    for _, r in top5.iterrows():
        ctx += (
            f"- {r['customer_id']} | {r['plan_type']} | Score: {r['churn_score']} | "
            f"NPS: {r['avg_nps_score']} | Login: {int(float(r['days_since_login']))} hari lalu | "
            f"Tipe: {r.get('customer_type', '-')}\n"
        )
    messages.append({"role": "system", "content": ctx})

    if req.customer_id:
        result = df[df["customer_id"].str.upper() == req.customer_id.upper()]
        if result.empty:
            raise HTTPException(status_code=404, detail=f"Pelanggan '{req.customer_id}' tidak ditemukan")
        row = result.iloc[0]
        detail = "DETAIL PELANGGAN YANG DITANYA:\n" + context_pelanggan(row)
        if "rekomendasi_llm" in row and pd.notna(row["rekomendasi_llm"]):
            detail += f"\nREKOMENDASI YANG SUDAH ADA:\n{row['rekomendasi_llm']}"
        messages.append({"role": "system", "content": detail})

    messages.append({"role": "system", "content": (
        "INSTRUKSI: Jawab LANGSUNG dan RINGKAS. "
        "Kalau ditanya 'siapa', sebutkan Customer ID. "
        "Gunakan data aktual di atas, bukan pengetahuan umum."
    )})
    messages.append({"role": "user", "content": req.message})
    return ChatResponse(reply=chat_llm(messages), customer_id=req.customer_id)


def _run_retensi(df_sorted: pd.DataFrame):
    global _retensi_progress
    total = len(df_sorted)
    _retensi_progress = {"running": True, "done": 0, "total": total, "status": "running"}
    rekomendasi_list, kategori_list, prioritas_list = [], [], []

    for i, (_, row) in enumerate(df_sorted.iterrows()):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": build_prompt_naratif(row)},
        ]
        rek = chat_llm_batch(messages)
        rekomendasi_list.append(rek)
        kategori_list.append(kategorisasi(rek))
        prioritas_list.append(
            "URGENT" if row["risk_level"] == "High" else
            "NORMAL" if row["risk_level"] == "Medium" else "LOW"
        )
        _retensi_progress["done"] = i + 1
        time.sleep(2)

        if (i + 1) % 50 == 0:
            df_cp = df_sorted.iloc[: i + 1].copy()
            df_cp["rekomendasi_llm"]   = rekomendasi_list
            df_cp["kategori_tindakan"] = kategori_list
            df_cp["prioritas_llm"]     = prioritas_list
            df_cp.to_csv(OUTPUT_CSV, index=False)

    df_out = df_sorted.copy()
    df_out["rekomendasi_llm"]   = rekomendasi_list
    df_out["kategori_tindakan"] = kategori_list
    df_out["prioritas_llm"]     = prioritas_list
    df_out.to_csv(OUTPUT_CSV, index=False)
    _retensi_progress.update({"running": False, "status": "done"})
    _buat_notifikasi(df_out[df_out["risk_level"] == "High"])


@app.post("/retensi-otomatis/start")
def start_retensi():
    if _retensi_progress["running"]:
        raise HTTPException(status_code=409, detail="Retensi otomatis sedang berjalan")
    df = get_df()
    df_sorted = pd.concat([
        df[df["risk_level"] == "High"].sort_values("churn_score", ascending=False),
        df[df["risk_level"] == "Medium"].sort_values("churn_score", ascending=False),
        df[df["risk_level"] == "Low"].sort_values("churn_score", ascending=False),
    ]).reset_index(drop=True)
    threading.Thread(target=_run_retensi, args=(df_sorted,), daemon=True).start()
    return {"status": "started", "total": len(df_sorted)}


@app.get("/retensi-otomatis/status")
def status_retensi():
    p = _retensi_progress
    return {**p, "percent": round(p["done"] / p["total"] * 100, 1) if p["total"] > 0 else 0}


@app.get("/retensi-otomatis/hasil")
def hasil_retensi(limit: int = 50, risk: Optional[str] = None):
    if not os.path.exists(OUTPUT_CSV):
        raise HTTPException(status_code=404, detail="Belum ada hasil. Jalankan /retensi-otomatis/start dulu.")
    df = pd.read_csv(OUTPUT_CSV)
    if risk:
        df = df[df["risk_level"] == risk.capitalize()]
    return df.head(limit).to_dict(orient="records")


@app.get("/notifikasi")
def get_notifikasi(hanya_belum_baca: bool = True, limit: int = 50):
    cfg = get_supabase()
    if cfg is None:
        raise HTTPException(status_code=503, detail="Supabase belum dikonfigurasi")
    params = {"select": "*", "order": "created_at.desc", "limit": str(limit)}
    if hanya_belum_baca:
        params["dibaca"] = "eq.false"
    r = requests.get(cfg["url"] + "/rest/v1/notifikasi", headers=_sb_headers(cfg), params=params, timeout=15)
    return r.json()


@app.patch("/notifikasi/{notif_id}/baca")
def tandai_dibaca(notif_id: str):
    cfg = get_supabase()
    if cfg is None:
        raise HTTPException(status_code=503, detail="Supabase belum dikonfigurasi")
    requests.patch(
        cfg["url"] + "/rest/v1/notifikasi",
        headers={**_sb_headers(cfg), "Prefer": "return=minimal"},
        params={"id": "eq." + notif_id},
        json={"dibaca": True},
        timeout=15,
    )
    return {"status": "ok"}


@app.patch("/notifikasi/baca-semua")
def baca_semua_notifikasi():
    cfg = get_supabase()
    if cfg is None:
        raise HTTPException(status_code=503, detail="Supabase belum dikonfigurasi")
    requests.patch(
        cfg["url"] + "/rest/v1/notifikasi",
        headers={**_sb_headers(cfg), "Prefer": "return=minimal"},
        params={"dibaca": "eq.false"},
        json={"dibaca": True},
        timeout=15,
    )
    return {"status": "ok"}


@app.post("/notifikasi/generate")
def generate_notifikasi():
    df = get_df()
    df_high = df[df["risk_level"] == "High"]
    if df_high.empty:
        return {"status": "ok", "dibuat": 0}
    _buat_notifikasi(df_high)
    return {"status": "ok", "dibuat": len(df_high)}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("SERVER_PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
