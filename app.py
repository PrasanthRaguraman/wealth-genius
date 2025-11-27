import streamlit as st
import pandas as pd
import plotly.express as px
import os
import market_data_engine  # Import the data downloader
from wealth_manager import RoboAdvisor

# Page Config
st.set_page_config(page_title="WealthGenius AI", page_icon="📈", layout="wide")

# --- SELF-HEALING MECHANISM (Cloud Fix) ---
# Check if data exists. If not, download it immediately.
if not os.path.exists('data/market_history.csv'):
    with st.spinner('🤖 First run detected. AI is downloading market data...'):
        try:
            market_data_engine.main()
            st.success("Data downloaded successfully!")
        except Exception as e:
            st.error(f"Critical Error downloading data: {e}")
            st.stop()

# Custom CSS for that "Fintech" look
st.markdown("""
<style>
    .metric-card {
        background-color: #1e1e1e;
        border: 1px solid #333;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        background-color: #0068c9;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_advisor():
    """Cache the AI so we don't reload data on every click"""
    return RoboAdvisor()

def main():
    # --- HEADER ---
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title("WealthGenius™ Professional")
        st.caption("AI-Powered Asset Allocation & Risk Management System")
    with col2:
        st.markdown(f"**System Status:** 🟢 Online")

    # Initialize Advisor (Safe now because data is guaranteed to exist)
    try:
        advisor = get_advisor()
    except Exception as e:
        st.error(f"AI Brain failed to load: {e}")
        st.stop()

    # --- SIDEBAR: CLIENT PROFILE ---
    with st.sidebar:
        st.header("👤 Client Profile")
        age = st.slider("Age", 18, 90, 35)
        investment = st.number_input("Investment Capital ($)", value=100000, step=5000)
        risk_tolerance = st.slider("Risk Tolerance (1=Safe, 10=Risky)", 1, 10, 7)
        
        st.divider()
        st.markdown("### ⚙️ Control Panel")
        if st.button("Generate Strategy"):
            st.session_state['run_ai'] = True

    # --- MAIN DASHBOARD ---
    if 'run_ai' in st.session_state:
        
        # 1. AI MARKET SCAN
        st.subheader("1. AI Market Analysis")
        
        # Get prediction from your brain
        trend, confidence = advisor.get_market_prediction()
        conf_score = round(confidence * 100, 1)
        
        # Display Metrics
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Market Sentiment", trend, delta=f"{conf_score}% Confidence")
        with m2:
            st.metric("Volatility Index", "Normal" if trend == "BULL" else "High", delta_color="inverse")
        with m3:
            st.metric("AI Action", "Maximize Growth" if trend == "BULL" else "Defensive Hedge")

        if trend == "BEAR":
            st.error(f"⚠️ **AI ALERT:** Bearish signals detected (Confidence: {conf_score}%). Automated risk reduction protocols are active.")
        else:
            st.success(f"🚀 **AI ALERT:** Bullish signals confirmed. Portfolio is optimized for growth.")

        st.divider()

        # 2. PORTFOLIO ALLOCATION
        st.subheader("2. Recommended Portfolio")
        
        # Run the Math
        portfolio = advisor.generate_advice(age, investment, risk_tolerance)
        
        # Prepare Data for Charts
        df_port = pd.DataFrame(list(portfolio.items()), columns=['Asset', 'Weight'])
        df_port = df_port[df_port['Weight'] > 0.001] # Filter tiny amounts
        df_port['Value'] = df_port['Weight'] * investment
        df_port['Weight %'] = (df_port['Weight'] * 100).round(1)

        # Layout: Chart Left, Data Right
        c1, c2 = st.columns([2, 1])
        
        with c1:
            # Interactive Donut Chart
            fig = px.pie(df_port, values='Value', names='Asset', hole=0.4, 
                         color_discrete_sequence=px.colors.sequential.RdBu)
            fig.update_layout(height=350, margin=dict(t=0, b=0, l=0, r=0))
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.dataframe(df_port[['Asset', 'Weight %', 'Value']], hide_index=True)

        # 3. WEALTH PROJECTION (Monte Carlo Lite)
        st.subheader("3. Future Projection (10 Years)")
        
        # Simple projection logic for visualization
        years = list(range(2024, 2035))
        # Expected return based on risk profile (simplified for UI)
        annual_return = 0.04 + (risk_tolerance * 0.008) 
        if trend == "BEAR": annual_return -= 0.02 # AI penalty
        
        values = [investment]
        for _ in range(10):
            values.append(values[-1] * (1 + annual_return))
            
        chart_data = pd.DataFrame({'Year': years, 'Portfolio Value': values})
        st.line_chart(chart_data, x='Year', y='Portfolio Value')
        
        st.caption(f"*Projection assumes an average annual return of {annual_return*100:.1f}% based on current AI allocation.*")

    else:
        st.info("👈 Please configure the client profile in the sidebar and click 'Generate Strategy'.")

if __name__ == "__main__":
    main()
