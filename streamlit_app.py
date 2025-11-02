"""
TP3 Model Compression Visualization Dashboard
Streamlit application to visualize TP3 results on model compression under energy constraints
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="TP3 Model Compression Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# CUSTOM CSS STYLING
# ==============================================================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# MAIN TITLE
# ==============================================================================
st.markdown('<div class="main-header">🤖 TP3: Model Compression Analysis Dashboard</div>', unsafe_allow_html=True)
st.markdown("---")

# ==============================================================================
# DATA LOADING FUNCTION
# ==============================================================================
@st.cache_data
def load_data(uploaded_file=None):
    """
    Load data from CSV or uploaded file with automatic column name normalization.
    
    This function accepts various column name formats and normalizes them to a standard format.
    Supports both CSV and Excel files.
    
    Parameters:
    -----------
    uploaded_file : UploadedFile, optional
        File uploaded through Streamlit's file_uploader widget
        
    Returns:
    --------
    pd.DataFrame or None
        Loaded and normalized dataframe, or None if loading failed
    """
    try:
        # Load data based on source
        if uploaded_file is not None:
            # Load from uploaded file
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(uploaded_file)
            else:
                st.error("❌ Unsupported file format. Use CSV or Excel (.xlsx, .xls)")
                return None
        else:
            # Try to load default file
            df = pd.read_csv('tp3_results.csv')
        
        # ==================================================================
        # COLUMN NAME NORMALIZATION
        # ==================================================================
        # Accepts multiple column name variants and converts them to standard format
        column_mapping = {
            # Accuracy variants
            'Top-1 Acc (%)': 'Accuracy (%)',
            'Top-1Acc(%)': 'Accuracy (%)',
            'Acc (%)': 'Accuracy (%)',
            'Accuracy': 'Accuracy (%)',
            'Top-1 Acc(%)': 'Accuracy (%)',
            
            # CO2 Emissions variants
            'Emissions (kgCO2eq)': 'CO2 Emissions (kg)',
            'Emissions(kgCO2eq)': 'CO2 Emissions (kg)',
            'CO2 Emissions': 'CO2 Emissions (kg)',
            'Emissions': 'CO2 Emissions (kg)',
            
            # Training Time variants
            'Train Time (s)': 'Training Time (s)',
            'Train Time(s)': 'Training Time (s)',
            'TrainTime(s)': 'Training Time (s)',
            'Training Time': 'Training Time (s)',
            
            # Energy Consumption variants
            'Energy (kWh)': 'Energy Consumption (kWh)',
            'Energy': 'Energy Consumption (kWh)',
            'Energy(kWh)': 'Energy Consumption (kWh)',
            
            # Other possible variants
            'Model Size': 'Model Size (MB)',
            'ModelSize(MB)': 'Model Size (MB)',
            'Params': 'Params (M)',
            'Params(M)': 'Params (M)',
            'FLOPs': 'FLOPs (G)',
            'FLOPs(G)': 'FLOPs (G)',
            'Latency': 'Latency (ms)',
            'Latency(ms)': 'Latency (ms)',
        }
        
        # Apply column renaming
        df.rename(columns=column_mapping, inplace=True)
        
        # Verify that essential columns are present
        required_columns = ['Accuracy (%)', 'Model Size (MB)', 'Training Time (s)', 
                           'Energy Consumption (kWh)', 'CO2 Emissions (kg)', 
                           'Params (M)', 'FLOPs (G)', 'Latency (ms)']
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            st.error(f"❌ Missing columns after normalization: {', '.join(missing_columns)}")
            st.info("💡 Columns present in your file: " + ", ".join(df.columns.tolist()))
            return None
        
        # ==================================================================
        # COMPUTE ADDITIONAL METRICS
        # ==================================================================
        # Energy efficiency: accuracy points per kWh consumed
        df['Efficiency (%/kWh)'] = df['Accuracy (%)'] / df['Energy Consumption (kWh)']
        
        # Size reduction percentage compared to baseline (largest model per backbone)
        df['Size Reduction (%)'] = 100 * (1 - df['Model Size (MB)'] / df.groupby('Backbone')['Model Size (MB)'].transform('max'))
        
        # Energy reduction percentage compared to baseline (highest energy per backbone)
        df['Energy Reduction (%)'] = 100 * (1 - df['Energy Consumption (kWh)'] / df.groupby('Backbone')['Energy Consumption (kWh)'].transform('max'))
        
        return df
        
    except FileNotFoundError:
        return None
    except Exception as e:
        st.error(f"❌ Error loading data: {e}")
        import traceback
        st.error(traceback.format_exc())
        return None

# ==============================================================================
# FILE UPLOADER
# ==============================================================================
st.sidebar.header("📂 Load Your Data")
uploaded_file = st.sidebar.file_uploader(
    "Upload your results file:",
    type=['csv', 'xlsx', 'xls'],
    help="Accepted formats: CSV, Excel (.xlsx, .xls)"
)

if uploaded_file is not None:
    st.sidebar.success(f"✅ File loaded: {uploaded_file.name}")
    df = load_data(uploaded_file)
else:
    st.sidebar.info("💡 No file uploaded. Attempting to load default file...")
    df = load_data()

# ==============================================================================
# MAIN APPLICATION
# ==============================================================================
if df is not None:
    # ==========================================================================
    # SIDEBAR FILTERS
    # ==========================================================================
    st.sidebar.header("🎛️ Filters")
    
    # Architecture filter
    backbones = st.sidebar.multiselect(
        "Select architecture:",
        options=df['Backbone'].unique(),
        default=df['Backbone'].unique()
    )
    
    # Scenario filter
    scenarios = st.sidebar.multiselect(
        "Select scenarios:",
        options=df['Scenario'].unique(),
        default=df['Scenario'].unique()
    )
    
    # Apply filters
    df_filtered = df[
        (df['Backbone'].isin(backbones)) & 
        (df['Scenario'].isin(scenarios))
    ]
    
    st.sidebar.markdown("---")
    st.sidebar.info(f"📊 {len(df_filtered)} configurations displayed")
    
    # ==========================================================================
    # TABS CREATION
    # ==========================================================================
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Overview", 
        "⚡ Energy & Performance", 
        "🎯 Compression",
        "📈 Comparisons",
        "🌍 Environmental Impact",
        "📋 Data"
    ])
    
    # ==========================================================================
    # TAB 1: OVERVIEW
    # ==========================================================================
    with tab1:
        st.header("📊 Results Overview")
        
        # Key metrics in 4 columns
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            best_accuracy = df_filtered['Accuracy (%)'].max()
            best_model = df_filtered.loc[df_filtered['Accuracy (%)'].idxmax(), 'Scenario']
            st.metric(
                "🏆 Best Accuracy",
                f"{best_accuracy:.2f}%",
                delta=f"{best_model}"
            )
        
        with col2:
            min_size = df_filtered['Model Size (MB)'].min()
            smallest_model = df_filtered.loc[df_filtered['Model Size (MB)'].idxmin(), 'Scenario']
            st.metric(
                "💾 Smallest Model",
                f"{min_size:.2f} MB",
                delta=f"{smallest_model}"
            )
        
        with col3:
            min_energy = df_filtered['Energy Consumption (kWh)'].min()
            most_efficient = df_filtered.loc[df_filtered['Energy Consumption (kWh)'].idxmin(), 'Scenario']
            st.metric(
                "⚡ Lowest Energy",
                f"{min_energy:.4f} kWh",
                delta=f"{most_efficient}"
            )
        
        with col4:
            best_efficiency = df_filtered['Efficiency (%/kWh)'].max()
            efficient_model = df_filtered.loc[df_filtered['Efficiency (%/kWh)'].idxmax(), 'Scenario']
            st.metric(
                "🎯 Best Efficiency",
                f"{best_efficiency:.0f} %/kWh",
                delta=f"{efficient_model}"
            )
        
        st.markdown("---")
        
        # Multi-criteria radar chart for top 5 scenarios
        st.subheader("🎯 Multi-Criteria Comparison (Top 5 Scenarios)")
        
        # Select top 5 by efficiency
        top5 = df_filtered.nlargest(5, 'Efficiency (%/kWh)')
        
        # Normalize metrics for radar chart (0-100 scale)
        metrics_to_normalize = ['Accuracy (%)', 'Efficiency (%/kWh)', 'Size Reduction (%)', 'Energy Reduction (%)']
        top5_normalized = top5.copy()
        
        for metric in metrics_to_normalize:
            if metric in top5.columns:
                max_val = top5[metric].max()
                min_val = top5[metric].min()
                if max_val != min_val:
                    top5_normalized[metric + '_norm'] = 100 * (top5[metric] - min_val) / (max_val - min_val)
                else:
                    top5_normalized[metric + '_norm'] = 100
        
        # Create radar chart
        fig_radar = go.Figure()
        
        categories = ['Accuracy', 'Efficiency', 'Size Reduction', 'Energy Reduction']
        
        for idx, row in top5_normalized.iterrows():
            values = [
                row.get('Accuracy (%)_norm', 0),
                row.get('Efficiency (%/kWh)_norm', 0),
                row.get('Size Reduction (%)_norm', 0),
                row.get('Energy Reduction (%)_norm', 0)
            ]
            
            fig_radar.add_trace(go.Scatterpolar(
                r=values,
                theta=categories,
                fill='toself',
                name=f"{row['Backbone']} - {row['Scenario']}"
            ))
        
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            showlegend=True,
            height=500,
            title="Normalized Performance Across Metrics"
        )
        
        st.plotly_chart(fig_radar, use_container_width=True)
        
        # Summary table
        st.subheader("📋 Summary Table")
        display_df = df_filtered[[
            'Backbone', 'Scenario', 'Accuracy (%)', 'Model Size (MB)', 
            'Energy Consumption (kWh)', 'Efficiency (%/kWh)'
        ]].sort_values('Efficiency (%/kWh)', ascending=False)
        
        st.dataframe(
            display_df.style.background_gradient(subset=['Accuracy (%)', 'Efficiency (%/kWh)'], cmap='Greens')
                           .background_gradient(subset=['Model Size (MB)', 'Energy Consumption (kWh)'], cmap='Reds_r')
                           .format({
                               'Accuracy (%)': '{:.2f}',
                               'Model Size (MB)': '{:.2f}',
                               'Energy Consumption (kWh)': '{:.6f}',
                               'Efficiency (%/kWh)': '{:.0f}'
                           }),
            use_container_width=True,
            height=400
        )
    
    # ==========================================================================
    # TAB 2: ENERGY & PERFORMANCE
    # ==========================================================================
    with tab2:
        st.header("⚡ Energy & Performance Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Energy Consumption vs Accuracy")
            fig_energy = px.scatter(
                df_filtered,
                x='Energy Consumption (kWh)',
                y='Accuracy (%)',
                color='Backbone',
                size='Model Size (MB)',
                hover_data=['Scenario', 'Training Time (s)'],
                title="Energy-Accuracy Trade-off"
            )
            fig_energy.update_layout(height=400)
            st.plotly_chart(fig_energy, use_container_width=True)
        
        with col2:
            st.subheader("Energy Efficiency by Scenario")
            fig_efficiency = px.bar(
                df_filtered.sort_values('Efficiency (%/kWh)', ascending=True),
                x='Efficiency (%/kWh)',
                y='Scenario',
                color='Backbone',
                orientation='h',
                title="Accuracy per kWh (higher is better)",
                text='Efficiency (%/kWh)'
            )
            fig_efficiency.update_traces(texttemplate='%{text:.0f}', textposition='outside')
            fig_efficiency.update_layout(height=400)
            st.plotly_chart(fig_efficiency, use_container_width=True)
        
        st.markdown("---")
        
        # Training Time vs Energy distributions
        col3, col4 = st.columns(2)
        
        with col3:
            st.subheader("Training Time Distribution")
            fig_time = px.box(
                df_filtered,
                x='Backbone',
                y='Training Time (s)',
                color='Backbone',
                title="Training Time by Architecture",
                points="all"
            )
            fig_time.update_layout(height=400)
            st.plotly_chart(fig_time, use_container_width=True)
        
        with col4:
            st.subheader("Energy Consumption Distribution")
            fig_energy_dist = px.box(
                df_filtered,
                x='Backbone',
                y='Energy Consumption (kWh)',
                color='Backbone',
                title="Energy Consumption by Architecture",
                points="all"
            )
            fig_energy_dist.update_layout(height=400)
            st.plotly_chart(fig_energy_dist, use_container_width=True)
        
        # Correlation heatmap
        st.subheader("🔥 Correlation Heatmap")
        numeric_cols = ['Accuracy (%)', 'Model Size (MB)', 'Training Time (s)', 
                       'Energy Consumption (kWh)', 'Params (M)', 'FLOPs (G)', 'Latency (ms)']
        corr_matrix = df_filtered[numeric_cols].corr()
        
        fig_corr = px.imshow(
            corr_matrix,
            text_auto='.2f',
            aspect="auto",
            color_continuous_scale='RdBu_r',
            title="Correlation Matrix of Metrics"
        )
        fig_corr.update_layout(height=500)
        st.plotly_chart(fig_corr, use_container_width=True)
    
    # ==========================================================================
    # TAB 3: COMPRESSION
    # ==========================================================================
    with tab3:
        st.header("🎯 Compression Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Model Size Comparison")
            fig_size = px.bar(
                df_filtered.sort_values('Model Size (MB)'),
                x='Scenario',
                y='Model Size (MB)',
                color='Backbone',
                title="Model Size (MB) by Scenario",
                text='Model Size (MB)'
            )
            fig_size.update_traces(texttemplate='%{text:.2f}', textposition='outside')
            fig_size.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig_size, use_container_width=True)
        
        with col2:
            st.subheader("Size Reduction (%)")
            fig_reduction = px.bar(
                df_filtered.sort_values('Size Reduction (%)', ascending=False),
                x='Scenario',
                y='Size Reduction (%)',
                color='Backbone',
                title="Size Reduction from Baseline (%)",
                text='Size Reduction (%)'
            )
            fig_reduction.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig_reduction.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig_reduction, use_container_width=True)
        
        st.markdown("---")
        
        # Accuracy vs Size trade-off
        st.subheader("Accuracy vs Model Size Trade-off")
        fig_tradeoff = px.scatter(
            df_filtered,
            x='Model Size (MB)',
            y='Accuracy (%)',
            color='Backbone',
            size='Energy Consumption (kWh)',
            hover_data=['Scenario'],
            title="Compression Trade-off: Accuracy vs Size",
            log_x=True
        )
        fig_tradeoff.update_layout(height=500)
        st.plotly_chart(fig_tradeoff, use_container_width=True)
        
        # Parameters and FLOPs
        col3, col4 = st.columns(2)
        
        with col3:
            st.subheader("Parameters (Millions)")
            fig_params = px.bar(
                df_filtered,
                x='Backbone',
                y='Params (M)',
                color='Scenario',
                title="Model Parameters by Configuration",
                barmode='group'
            )
            fig_params.update_layout(height=400)
            st.plotly_chart(fig_params, use_container_width=True)
        
        with col4:
            st.subheader("FLOPs (Giga)")
            fig_flops = px.bar(
                df_filtered,
                x='Backbone',
                y='FLOPs (G)',
                color='Scenario',
                title="Computational Complexity (GFLOPs)",
                barmode='group'
            )
            fig_flops.update_layout(height=400)
            st.plotly_chart(fig_flops, use_container_width=True)
    
    # ==========================================================================
    # TAB 4: COMPARISONS
    # ==========================================================================
    with tab4:
        st.header("📈 Detailed Comparisons")
        
        # Scenario selection for comparison
        st.subheader("Select scenarios to compare")
        scenarios_to_compare = st.multiselect(
            "Choose scenarios:",
            options=df_filtered['Scenario'].unique(),
            default=df_filtered['Scenario'].unique()[:3]
        )
        
        if len(scenarios_to_compare) > 0:
            df_compare = df_filtered[df_filtered['Scenario'].isin(scenarios_to_compare)]
            
            # Create subplot with 6 charts
            fig_multi = make_subplots(
                rows=2, cols=3,
                subplot_titles=('Accuracy', 'Model Size', 'Energy', 
                               'Training Time', 'Latency', 'CO2 Emissions'),
                specs=[[{'type': 'bar'}, {'type': 'bar'}, {'type': 'bar'}],
                       [{'type': 'bar'}, {'type': 'bar'}, {'type': 'bar'}]]
            )
            
            # Add traces for each configuration
            for idx, row in df_compare.iterrows():
                label = f"{row['Backbone']}-{row['Scenario']}"
                
                # Row 1
                fig_multi.add_trace(
                    go.Bar(name=label, x=[label], y=[row['Accuracy (%)']]),
                    row=1, col=1
                )
                fig_multi.add_trace(
                    go.Bar(name=label, x=[label], y=[row['Model Size (MB)']]),
                    row=1, col=2
                )
                fig_multi.add_trace(
                    go.Bar(name=label, x=[label], y=[row['Energy Consumption (kWh)']]),
                    row=1, col=3
                )
                
                # Row 2
                fig_multi.add_trace(
                    go.Bar(name=label, x=[label], y=[row['Training Time (s)']]),
                    row=2, col=1
                )
                fig_multi.add_trace(
                    go.Bar(name=label, x=[label], y=[row['Latency (ms)']]),
                    row=2, col=2
                )
                fig_multi.add_trace(
                    go.Bar(name=label, x=[label], y=[row['CO2 Emissions (kg)']]),
                    row=2, col=3
                )
            
            fig_multi.update_layout(
                height=800,
                showlegend=False,
                title_text="Multi-Metric Comparison"
            )
            
            st.plotly_chart(fig_multi, use_container_width=True)
            
            # Detailed comparison table
            st.subheader("📊 Detailed Comparison Table")
            compare_table = df_compare[[
                'Backbone', 'Scenario', 'Accuracy (%)', 'Model Size (MB)',
                'Training Time (s)', 'Energy Consumption (kWh)', 
                'CO2 Emissions (kg)', 'Latency (ms)', 'Efficiency (%/kWh)'
            ]]
            
            st.dataframe(
                compare_table.style.format({
                    'Accuracy (%)': '{:.2f}',
                    'Model Size (MB)': '{:.2f}',
                    'Training Time (s)': '{:.2f}',
                    'Energy Consumption (kWh)': '{:.6f}',
                    'CO2 Emissions (kg)': '{:.6f}',
                    'Latency (ms)': '{:.2f}',
                    'Efficiency (%/kWh)': '{:.0f}'
                }),
                use_container_width=True
            )
        else:
            st.warning("⚠️ Please select at least one scenario for comparison.")
    
    # ==========================================================================
    # TAB 5: ENVIRONMENTAL IMPACT
    # ==========================================================================
    with tab5:
        st.header("🌍 Environmental Impact")
        
        # Global metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            total_co2 = df_filtered['CO2 Emissions (kg)'].sum()
            st.metric("Total CO2 Emissions", f"{total_co2:.4f} kg", 
                     help="Total CO2 emissions for all scenarios")
        
        with col2:
            total_energy = df_filtered['Energy Consumption (kWh)'].sum()
            st.metric("Total Energy Consumed", f"{total_energy:.4f} kWh",
                     help="Total energy consumed for training")
        
        with col3:
            avg_efficiency = df_filtered['Efficiency (%/kWh)'].mean()
            st.metric("Average Efficiency", f"{avg_efficiency:.0f} %/kWh",
                     help="Average energy efficiency")
        
        st.markdown("---")
        
        # CO2 Emissions by scenario
        col4, col5 = st.columns(2)
        
        with col4:
            st.subheader("CO2 Emissions by Scenario")
            fig_co2 = px.bar(
                df_filtered.sort_values('CO2 Emissions (kg)'),
                x='Scenario',
                y='CO2 Emissions (kg)',
                color='Backbone',
                title="Carbon Footprint (kg CO2eq)",
                text='CO2 Emissions (kg)'
            )
            fig_co2.update_traces(texttemplate='%{text:.4f}', textposition='outside')
            fig_co2.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig_co2, use_container_width=True)
        
        with col5:
            st.subheader("Energy Reduction vs Baseline")
            fig_energy_red = px.bar(
                df_filtered.sort_values('Energy Reduction (%)', ascending=False),
                x='Scenario',
                y='Energy Reduction (%)',
                color='Backbone',
                title="Energy Savings Compared to Baseline (%)",
                text='Energy Reduction (%)'
            )
            fig_energy_red.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig_energy_red.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig_energy_red, use_container_width=True)
        
        # Environmental equivalences
        st.subheader("🌱 Environmental Equivalences")
        
        # Calculate savings compared to baseline
        baseline_energy = df[df['Scenario'] == 'Baseline']['Energy Consumption (kWh)'].values
        if len(baseline_energy) > 0:
            best_compressed = df_filtered.loc[df_filtered['Efficiency (%/kWh)'].idxmax()]
            energy_saved = baseline_energy[0] - best_compressed['Energy Consumption (kWh)']
            
            col6, col7, col8 = st.columns(3)
            
            with col6:
                # Equivalent in km driven by electric car
                km_car = energy_saved * 5  # Approximation: 1 kWh = 5 km for electric car
                st.info(f"💡 **Energy Savings**\n\n{energy_saved:.4f} kWh\n\n≈ {km_car:.1f} km in electric car")
            
            with col7:
                # Equivalent in smartphone charges
                phone_charges = energy_saved / 0.015  # 1 smartphone charge ≈ 0.015 kWh
                st.info(f"📱 **Equivalent**\n\n{phone_charges:.0f} smartphone\ncharges")
            
            with col8:
                # Equivalent in trees planted
                trees = (best_compressed['CO2 Emissions (kg)'] / 21) * 365  # 1 tree absorbs ~21kg CO2/year
                st.info(f"🌳 **To offset CO2**\n\n{trees:.2f} trees\nfor 1 year")
        
        # Sunburst chart - CO2 emissions distribution
        st.subheader("CO2 Emissions Distribution")
        fig_sunburst = px.sunburst(
            df_filtered,
            path=['Backbone', 'Scenario'],
            values='CO2 Emissions (kg)',
            title="CO2 Emissions Breakdown by Architecture and Scenario"
        )
        fig_sunburst.update_layout(height=500)
        st.plotly_chart(fig_sunburst, use_container_width=True)
    
    # ==========================================================================
    # TAB 6: RAW DATA
    # ==========================================================================
    with tab6:
        st.header("📋 Raw Data")
        
        st.subheader("Complete Dataset")
        st.dataframe(df_filtered, use_container_width=True, height=500)
        
        # Descriptive statistics
        st.subheader("📊 Descriptive Statistics")
        st.dataframe(df_filtered.describe(), use_container_width=True)
        
        # Data export
        st.subheader("💾 Export Data")
        
        col1, col2 = st.columns(2)
        
        with col1:
            csv = df_filtered.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name="tp3_filtered_results.csv",
                mime="text/csv"
            )
        
        with col2:
            # Export to JSON
            json_str = df_filtered.to_json(orient='records', indent=2)
            st.download_button(
                label="📥 Download JSON",
                data=json_str,
                file_name="tp3_filtered_results.json",
                mime="application/json"
            )

    # ==========================================================================
    # FOOTER
    # ==========================================================================
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem 0;'>
        <p><strong>TP3: Model Compression Dashboard</strong></p>
        <p>Analysis of model compression under energy constraints</p>
        <p>🎓 Academic Project - Pruning & Quantization with CodeCarbon</p>
    </div>
    """, unsafe_allow_html=True)

else:
    # ==========================================================================
    # ERROR MESSAGE WITH INSTRUCTIONS
    # ==========================================================================
    st.error("❌ Unable to load data.")
    
    st.markdown("---")
    st.subheader("📂 How to Load Your Data?")
    
    st.markdown("""
    ### Option 1: Direct Upload (RECOMMENDED) 👈
    
    Use the **"Browse files"** button in the left sidebar to upload your file.
    
    **Accepted formats:**
    - 📄 CSV (`.csv`)
    - 📊 Excel (`.xlsx`, `.xls`)
    
    ---
    
    ### Option 2: Default File
    
    Place a file named `tp3_results.csv` in the same folder as `streamlit_app.py`
    
    ---
    
    ### 📋 Required File Format
    
    Your file must contain these **10 columns** (in any order):
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        1. `Backbone` (text)
        2. `Scenario` (text)
        3. `Accuracy (%)` (number)
        4. `Model Size (MB)` (number)
        5. `Training Time (s)` (number)
        """)
    
    with col2:
        st.markdown("""
        6. `Energy Consumption (kWh)` (number)
        7. `CO2 Emissions (kg)` (number)
        8. `Params (M)` (number)
        9. `FLOPs (G)` (number)
        10. `Latency (ms)` (number)
        """)
    
    st.markdown("---")
    
    st.subheader("📝 CSV Format Example")
    
    st.code("""
Backbone,Scenario,Accuracy (%),Model Size (MB),Training Time (s),Energy Consumption (kWh),CO2 Emissions (kg),Params (M),FLOPs (G),Latency (ms)
ViT-Tiny,Baseline,78.16,21.15,1177.06,0.017148,0.004894,5.72,1.08,1808.79
ViT-Tiny,PTQ,70.17,0.74,354.37,0.005168,0.001475,5.72,1.08,1602.06
ResNet18,Baseline,82.40,44.59,2004.47,0.029116,0.008311,11.69,1.82,2789.66
    """, language="csv")
    
    st.info("💡 **Tip:** Export your results from Python with `df.to_csv('tp3_results.csv', index=False)`")