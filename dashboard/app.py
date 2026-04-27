import streamlit as st
import sqlite3
import pandas as pd
import os
from PIL import Image

# Streamlit Page Config
st.set_page_config(
    page_title="Campus Traffic Violations Dashboard",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern design
st.markdown("""
    <style>
    .main {
        background-color: #f4f6f9;
    }
    .metric-card {
        background-color: white;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
    .metric-value {
        font-size: 36px;
        font-weight: bold;
        color: #1f77b4;
    }
    .metric-label {
        font-size: 16px;
        color: #7f8c8d;
    }
    .violation-title {
        color: #e74c3c;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Database Connection
DB_PATH = "../violations.db"

def get_connection():
    if not os.path.exists(DB_PATH):
        st.error(f"Database not found at {DB_PATH}. Please run the main pipeline first.")
        st.stop()
    return sqlite3.connect(DB_PATH)

def fetch_data():
    conn = get_connection()
    query = "SELECT * FROM violations ORDER BY timestamp DESC"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

st.title("🚦 Smart Campus Traffic Violation System")
st.markdown("### Real-time Analytics & Evidence Dashboard")

# Fetch Data
df = fetch_data()

if df.empty:
    st.info("No violations recorded yet. Waiting for data...")
else:
    # Top Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    
    total_violations = len(df)
    overspeeding = len(df[df['violation_type'] == 'Overspeeding'])
    no_helmet = len(df[df['violation_type'] == 'No Helmet'])
    avg_speed = df['speed'].mean()
    
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{total_violations}</div><div class="metric-label">Total Violations</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{overspeeding}</div><div class="metric-label">Overspeeding</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{no_helmet}</div><div class="metric-label">No Helmet</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_speed:.1f} km/h</div><div class="metric-label">Average Speed</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    # Layout for charts and data
    col_chart, col_data = st.columns([1, 2])

    with col_chart:
        st.subheader("📊 Violation Breakdown")
        violation_counts = df['violation_type'].value_counts().reset_index()
        violation_counts.columns = ['Violation Type', 'Count']
        st.bar_chart(violation_counts.set_index('Violation Type'))

    with col_data:
        st.subheader("📋 Recent Violation Logs")
        # Format the dataframe for display
        display_df = df[['timestamp', 'violation_type', 'vehicle_class', 'speed', 'plate_text']].copy()
        display_df.columns = ['Timestamp', 'Type', 'Vehicle', 'Speed (km/h)', 'License Plate']
        st.dataframe(display_df, use_container_width=True)

    st.markdown("---")
    st.subheader("📸 Recent Evidence Captures")

    # Display evidence images
    recent_evidence = df.head(8) # show latest 8
    
    # Create rows of 4 columns
    for i in range(0, len(recent_evidence), 4):
        cols = st.columns(4)
        for j, col in enumerate(cols):
            if i + j < len(recent_evidence):
                row = recent_evidence.iloc[i + j]
                img_path = os.path.join("..", row['img_path'])
                with col:
                    try:
                        if os.path.exists(img_path):
                            image = Image.open(img_path)
                            st.image(image, use_container_width=True)
                        else:
                            st.warning("Evidence image missing")
                    except Exception as e:
                        st.error(f"Error loading image")
                    
                    st.markdown(f"**Type:** <span class='violation-title'>{row['violation_type']}</span>", unsafe_allow_html=True)
                    st.markdown(f"**Plate:** {row['plate_text']} | **Speed:** {row['speed']:.1f} km/h")
                    st.caption(f"{row['timestamp']}")

# Sidebar Filters
st.sidebar.title("🔍 Filters")
if not df.empty:
    selected_type = st.sidebar.multiselect("Violation Type", df['violation_type'].unique(), default=df['violation_type'].unique())
    selected_class = st.sidebar.multiselect("Vehicle Class", df['vehicle_class'].unique(), default=df['vehicle_class'].unique())
    
    st.sidebar.markdown("---")
    st.sidebar.info("Dashboard refreshes automatically when you reload the page.")
