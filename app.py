import os, time, threading, random
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from datetime import datetime, timedelta, timezone
from sqlalchemy import create_engine, text
from sklearn.ensemble import IsolationForest
from dotenv import load_dotenv
import bcrypt
from streamlit_autorefresh import st_autorefresh

# =========================
# Config & DB
# =========================
st.set_page_config(page_title="Real-Time Call Quality Analyzer", layout="wide")
load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///callqos.db")
engine = create_engine(DATABASE_URL, future=True)

# UTC now helper
def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)

# Create tables if not exist
def bootstrap_db():
    with engine.begin() as conn:
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role in ('Admin','Engineer','Analyst'))
        );
        """))
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS call_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            call_id TEXT NOT NULL,
            ts TIMESTAMP NOT NULL,
            site TEXT,
            region TEXT,
            device TEXT,
            latency_ms REAL,
            jitter_ms REAL,
            packet_loss_pct REAL,
            qos_score REAL,
            anomaly INTEGER DEFAULT 0
        );
        """))
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS alert_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            min_qos INTEGER NOT NULL DEFAULT 70,
            active INTEGER NOT NULL DEFAULT 1
        );
        """))
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS alert_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            call_id TEXT NOT NULL,
            ts TIMESTAMP NOT NULL,
            qos_score REAL NOT NULL,
            rule_id INTEGER NOT NULL,
            message TEXT
        );
        """))
        # Seed admin user
        row = conn.execute(text("SELECT COUNT(*) FROM users")).scalar()
        if row == 0:
            pwd = bcrypt.hashpw(b"admin", bcrypt.gensalt()).decode()
            conn.execute(text(
                "INSERT INTO users (username, password_hash, role) VALUES (:u,:p,'Admin')"
            ), {"u":"admin","p":pwd})
        # Seed alert rule
        cnt = conn.execute(text("SELECT COUNT(*) FROM alert_rules")).scalar()
        if cnt == 0:
            conn.execute(text("INSERT INTO alert_rules (min_qos, active) VALUES (70,1)"))

bootstrap_db()

# =========================
# QoS & Anomaly logic
# =========================
def qos_score(latency_ms, jitter_ms, loss_pct):
    # Clip inputs to reasonable ranges
    lat = min(max(latency_ms, 0), 200)
    jit = min(max(jitter_ms, 0), 50)
    los = min(max(loss_pct, 0), 20)
    # Normalize 0..1
    lat_n = lat / 200.0
    jit_n = jit / 50.0
    los_n = los / 20.0
    score = 100 - (0.4*lat_n + 0.3*jit_n + 0.3*los_n) * 100
    return float(np.clip(score, 0, 100))

def detect_anomaly_iforest(df):
    # df with columns: latency_ms, jitter_ms, packet_loss_pct
    if df.shape[0] < 50:
        return np.zeros(len(df), dtype=int)  # too little data
    X = df[["latency_ms","jitter_ms","packet_loss_pct"]].to_numpy()
    try:
        model = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
        preds = model.fit_predict(X)  # -1 anomaly, 1 normal
        return (preds == -1).astype(int)
    except Exception:
        return np.zeros(len(df), dtype=int)

# =========================
# Auth helpers
# =========================
def check_password(u, p):
    with engine.begin() as conn:
        row = conn.execute(text("SELECT password_hash, role FROM users WHERE username=:u"),
                           {"u":u}).mappings().first()
    if not row:
        return False, None
    ok = bcrypt.checkpw(p.encode(), row["password_hash"].encode())
    return ok, row["role"] if ok else None

def require_login():
    if "user" not in st.session_state:
        login()

def login():
    st.title("🔐 Login")
    u = st.text_input("Username", value="admin")
    p = st.text_input("Password", type="password", value="admin")
    if st.button("Sign in", type="primary"):
        ok, role = check_password(u, p)
        if ok:
            st.session_state.user = u
            st.session_state.role = role
            st.success(f"Welcome {u} ({role})")
            st.rerun()
        else:
            st.error("Invalid credentials")

# =========================
# Background: Simulator & Alerts
# =========================
@st.cache_resource
def get_simulator_state():
    return {"stop": threading.Event(), "thread": None}

def insert_metric_row(call_id, ts, site, region, device, latency, jitter, loss):
    score = qos_score(latency, jitter, loss)
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO call_metrics
            (call_id, ts, site, region, device, latency_ms, jitter_ms, packet_loss_pct, qos_score, anomaly)
            VALUES (:cid,:ts,:site,:region,:device,:lat,:jit,:loss,:score,0)
        """), dict(cid=call_id, ts=ts, site=site, region=region, device=device,
                   lat=latency, jit=jitter, loss=loss, score=score))

def simulator_worker(stop_evt):
    sites = ["SFO","NYC","BLR","DEL","SIN","FRA"]
    regions = {"SFO":"NA","NYC":"NA","BLR":"APAC","DEL":"APAC","SIN":"APAC","FRA":"EU"}
    devices = ["SBC-1","SBC-2","SBC-3","GW-1","GW-2","GW-3"]
    while not stop_evt.is_set():
        ts = utcnow()
        for _ in range(20):  # burst of calls per tick
            site = random.choice(sites)
            region = regions[site]
            device = random.choice(devices)
            # Draw metrics (with occasional spikes)
            latency = abs(np.random.normal(60, 25))
            jitter  = abs(np.random.normal(10, 5))
            loss    = max(0, np.random.normal(1.0, 1.2))
            # occasional degradation
            if random.random() < 0.12:
                latency += random.uniform(80, 200)
                jitter  += random.uniform(15, 40)
                loss    += random.uniform(3, 10)
            call_id = f"C{int(time.time()*1000)}-{random.randint(1000,9999)}"
            insert_metric_row(call_id, ts, site, region, device, latency, jitter, loss)
        stop_evt.wait(1.0)

@st.cache_resource
def get_alert_state():
    return {"stop": threading.Event(), "thread": None}

def get_active_rule():
    with engine.begin() as conn:
        row = conn.execute(text("SELECT id, min_qos FROM alert_rules WHERE active=1 LIMIT 1")).mappings().first()
    if not row:
        return 1, 70
    return row["id"], row["min_qos"]

def alerts_worker(stop_evt):
    seen = set()  # simple dedup
    while not stop_evt.is_set():
        rule_id, min_qos = get_active_rule()
        cutoff = utcnow() - timedelta(seconds=10)
        with engine.begin() as conn:
            rows = conn.execute(text("""
                SELECT call_id, ts, qos_score FROM call_metrics
                WHERE ts >= :cutoff AND qos_score < :thresh
                ORDER BY ts DESC LIMIT 500
            """), {"cutoff": cutoff, "thresh": min_qos}).mappings().all()
            for r in rows:
                key = (r["call_id"], float(r["qos_score"]))
                if key in seen:
                    continue
                seen.add(key)
                conn.execute(text("""
                    INSERT INTO alert_events (call_id, ts, qos_score, rule_id, message)
                    VALUES (:c,:t,:q,:rid,:m)
                """), {"c": r["call_id"], "t": r["ts"], "q": r["qos_score"], "rid": rule_id,
                       "m": f"QoS {r['qos_score']:.1f} below {min_qos}"})
        stop_evt.wait(5.0)

# =========================
# Pages
# =========================
def page_admin():
    st.header("⚙️ Admin")
    with st.expander("Users"):
        new_u = st.text_input("New username")
        new_p = st.text_input("New password", type="password")
        role = st.selectbox("Role", ["Admin","Engineer","Analyst"])
        if st.button("Create user"):
            if new_u and new_p:
                try:
                    with engine.begin() as conn:
                        ph = bcrypt.hashpw(new_p.encode(), bcrypt.gensalt()).decode()
                        conn.execute(text("""
                            INSERT INTO users (username, password_hash, role) VALUES (:u,:p,:r)
                        """), {"u":new_u, "p":ph, "r":role})
                    st.success("User created")
                except Exception as e:
                    st.error(str(e))
    with st.expander("Alert Rule"):
        rid, mq = get_active_rule()
        new_mq = st.slider("Minimum QoS threshold", 40, 95, int(mq))
        if st.button("Save rule"):
            with engine.begin() as conn:
                conn.execute(text("UPDATE alert_rules SET min_qos=:v WHERE id=:i"),
                             {"v": int(new_mq), "i": rid})
            st.success("Rule updated")
    with st.expander("Simulator (demo data)"):
        sim = get_simulator_state()
        if sim["thread"] is None or not sim["thread"].is_alive():
            if st.button("▶️ Start simulator"):
                sim["stop"].clear()
                t = threading.Thread(target=simulator_worker, args=(sim["stop"],), daemon=True)
                sim["thread"] = t
                t.start()
                st.toast("Simulator started")
        else:
            if st.button("⏹ Stop simulator"):
                sim["stop"].set()
                st.toast("Simulator stopping…")
        st.caption("Simulator generates synthetic call metrics ~20 rows/sec.")

def fetch_recent(minutes=10):
    since = utcnow() - timedelta(minutes=minutes)
    with engine.begin() as conn:
        rows = conn.execute(text("""
            SELECT * FROM call_metrics
            WHERE ts >= :since
            ORDER BY ts DESC
        """), {"since": since}).mappings().all()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"])
    return df

def page_live_monitor():
    st.header("📡 Live Monitor")
    st.caption("Auto-refreshing every 3 seconds")
    st_autorefresh(interval=3000, key="rf1")
    col1, col2, col3, col4 = st.columns(4)
    df = fetch_recent(minutes=10)
    if df.empty:
        st.info("No data yet. Start the simulator (Admin) or ingest data.")
        return
    # KPIs
    rid, mq = get_active_rule()
    below = (df["qos_score"] < mq).mean() * 100
    col1.metric("Calls (10 min)", f"{len(df):,}")
    col2.metric("Avg QoS", f"{df['qos_score'].mean():.1f}")
    col3.metric(f"% Below {mq}", f"{below:.1f}%")
    col4.metric("Anomalies (iforest est.)", f"{int((df['qos_score']<mq).sum())}")

    # Worst calls
    st.subheader("Worst calls (last 10 minutes)")
    worst = df.sort_values("qos_score").head(30)[
        ["ts","call_id","site","region","device","latency_ms","jitter_ms","packet_loss_pct","qos_score"]
    ]
    st.dataframe(worst, use_container_width=True, height=320)

def page_heatmap():
    st.header("🗺️ Quality Heatmap")
    st_autorefresh(interval=5000, key="rf2")
    minutes = st.slider("Window (minutes)", 5, 120, 30)
    df = fetch_recent(minutes=minutes)
    if df.empty:
        st.info("No data in selected window.")
        return
    df["minute"] = df["ts"].dt.floor("min")
    heat = df.groupby(["site","minute"])["qos_score"].mean().reset_index()
    pivot = heat.pivot(index="site", columns="minute", values="qos_score").fillna(np.nan)
    fig = px.imshow(pivot, aspect="auto", origin="lower",
                    labels=dict(color="QoS"), title="Average QoS by Site & Minute")
    st.plotly_chart(fig, use_container_width=True)

def page_alerts():
    st.header("🚨 Alerts")
    st_autorefresh(interval=4000, key="rf3")
    st.write("Newest first")
    with engine.begin() as conn:
        rows = conn.execute(text("""
            SELECT * FROM alert_events ORDER BY ts DESC LIMIT 200
        """)).mappings().all()
    if rows:
        df = pd.DataFrame(rows)
        df["ts"] = pd.to_datetime(df["ts"])
        st.dataframe(df[["ts","call_id","qos_score","message"]], use_container_width=True, height=480)
    else:
        st.info("No alerts yet.")

def page_export():
    st.header("📤 Export")
    start = st.date_input("Start date", datetime.utcnow().date() - timedelta(days=1))
    end   = st.date_input("End date", datetime.utcnow().date())
    site  = st.text_input("Site filter (optional)", "")
    if st.button("Fetch"):
        with engine.begin() as conn:
            q = """
                SELECT * FROM call_metrics
                WHERE date(ts) BETWEEN :s AND :e
            """
            params = {"s": start, "e": end}
            if site.strip():
                q += " AND site = :site"
                params["site"] = site.strip()
            q += " ORDER BY ts"
            rows = conn.execute(text(q), params).mappings().all()
        if rows:
            df = pd.DataFrame(rows)
            csv = df.to_csv(index=False).encode()
            st.success(f"{len(df):,} rows")
            st.download_button("Download CSV", data=csv, file_name="call_metrics.csv", mime="text/csv")
            st.dataframe(df.head(200), use_container_width=True, height=400)
        else:
            st.info("No rows in that range.")

# Start alert watcher once
def ensure_alerts_running():
    al = get_alert_state()
    if al["thread"] is None or not al["thread"].is_alive():
        al["stop"].clear()
        t = threading.Thread(target=alerts_worker, args=(al["stop"],), daemon=True)
        al["thread"] = t
        t.start()

# =========================
# Main
# =========================
def main():
    if "user" not in st.session_state:
        login()
        return

    ensure_alerts_running()

    st.sidebar.title("Navigation")
    st.sidebar.write(f"👤 {st.session_state.user} ({st.session_state.role})")
    pages = ["📡 Live Monitor", "🗺️ Heatmap", "🚨 Alerts", "📤 Export"]
    if st.session_state.role == "Admin":
        pages = ["⚙️ Admin"] + pages
    choice = st.sidebar.radio("Go to", pages, index=0)

    if choice == "⚙️ Admin":
        page_admin()
    elif choice == "📡 Live Monitor":
        page_live_monitor()
    elif choice == "🗺️ Heatmap":
        page_heatmap()
    elif choice == "🚨 Alerts":
        page_alerts()
    elif choice == "📤 Export":
        page_export()

    if st.sidebar.button("Logout"):
        st.session_state.clear()
        st.rerun()

if __name__ == "__main__":
    main()
