import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class IndianStockAnalyzer:
    def __init__(self):
        """Initialize the Indian Stock Market Analyzer"""
        # Major Indian stocks for analysis
        self.stock_symbols = {
            'RELIANCE.NS': 'Reliance Industries',
            'TCS.NS': 'Tata Consultancy Services', 
            'HDFCBANK.NS': 'HDFC Bank',
            'INFY.NS': 'Infosys',
            'HINDUNILVR.NS': 'Hindustan Unilever',
            'ITC.NS': 'ITC Limited',
            'SBIN.NS': 'State Bank of India',
            'BHARTIARTL.NS': 'Bharti Airtel',
            'ASIANPAINT.NS': 'Asian Paints',
            'MARUTI.NS': 'Maruti Suzuki'
        }

        # Index symbols
        self.indices = {
            '^NSEI': 'Nifty 50',
            '^BSESN': 'BSE Sensex',
            '^NSEBANK': 'Bank Nifty'
        }

        self.data = {}
        self.returns = {}
        self.analysis_results = {}

    def fetch_data(self, period="2y", interval="1d"):
        """
        Fetch historical data for stocks and indices

        Parameters:
        period (str): Data period - '1y', '2y', '5y', 'max'
        interval (str): Data interval - '1d', '1wk', '1mo'
        """
        print("📊 Fetching Indian stock market data...")

        # Fetch stock data
        all_symbols = list(self.stock_symbols.keys()) + list(self.indices.keys())

        try:
            # Download data for all symbols at once for efficiency
            data = yf.download(all_symbols, period=period, interval=interval, 
                             group_by='ticker', auto_adjust=True, progress=False)

            # Store data for each symbol
            for symbol in all_symbols:
                if len(all_symbols) == 1:
                    self.data[symbol] = data
                else:
                    self.data[symbol] = data[symbol].dropna()

                # Calculate returns
                self.returns[symbol] = self.data[symbol]['Close'].pct_change().dropna()

            print(f"✅ Successfully fetched data for {len(all_symbols)} symbols")
            print(f"📅 Data period: {self.data[list(self.data.keys())[0]].index[0].strftime('%Y-%m-%d')} to {self.data[list(self.data.keys())[0]].index[-1].strftime('%Y-%m-%d')}")

        except Exception as e:
            print(f"❌ Error fetching data: {str(e)}")

    def calculate_key_metrics(self):
        """Calculate key performance and risk metrics"""
        print("📈 Calculating key metrics...")

        metrics = {}

        for symbol in self.stock_symbols.keys():
            if symbol in self.data:
                prices = self.data[symbol]['Close']
                returns = self.returns[symbol]

                # Performance metrics
                total_return = (prices.iloc[-1] / prices.iloc[0] - 1) * 100
                annualized_return = (((prices.iloc[-1] / prices.iloc[0]) ** (252/len(prices))) - 1) * 100

                # Risk metrics
                volatility = returns.std() * np.sqrt(252) * 100  # Annualized volatility
                sharpe_ratio = (annualized_return - 7) / volatility  # Assuming 7% risk-free rate

                # Price metrics
                current_price = prices.iloc[-1]
                max_price = prices.max()
                min_price = prices.min()

                metrics[symbol] = {
                    'Company': self.stock_symbols[symbol],
                    'Current_Price': round(current_price, 2),
                    'Total_Return_%': round(total_return, 2),
                    'Annualized_Return_%': round(annualized_return, 2),
                    'Volatility_%': round(volatility, 2),
                    'Sharpe_Ratio': round(sharpe_ratio, 2),
                    'Max_Price': round(max_price, 2),
                    'Min_Price': round(min_price, 2),
                    'Price_Range_%': round(((max_price - min_price) / min_price) * 100, 2)
                }

        self.analysis_results['metrics'] = pd.DataFrame(metrics).T
        print("✅ Metrics calculated successfully")

    def analyze_correlations(self):
        """Analyze correlations between stocks"""
        print("🔗 Analyzing stock correlations...")

        # Create returns matrix
        returns_matrix = pd.DataFrame()
        for symbol in self.stock_symbols.keys():
            if symbol in self.returns:
                returns_matrix[self.stock_symbols[symbol]] = self.returns[symbol]

        # Calculate correlation matrix
        correlation_matrix = returns_matrix.corr()
        self.analysis_results['correlations'] = correlation_matrix

        print("✅ Correlation analysis completed")

    def sector_analysis(self):
        """Analyze performance by sectors"""
        # Simplified sector classification
        sectors = {
            'Technology': ['TCS.NS', 'INFY.NS'],
            'Banking': ['HDFCBANK.NS', 'SBIN.NS'],
            'Telecom': ['BHARTIARTL.NS'],
            'FMCG': ['HINDUNILVR.NS', 'ITC.NS'],
            'Energy': ['RELIANCE.NS'],
            'Consumer': ['MARUTI.NS', 'ASIANPAINT.NS']
        }

        sector_performance = {}

        for sector, stocks in sectors.items():
            sector_returns = []
            for stock in stocks:
                if stock in self.analysis_results['metrics'].index:
                    sector_returns.append(self.analysis_results['metrics'].loc[stock, 'Annualized_Return_%'])

            if sector_returns:
                sector_performance[sector] = {
                    'Avg_Return_%': round(np.mean(sector_returns), 2),
                    'Num_Stocks': len(sector_returns)
                }

        self.analysis_results['sectors'] = pd.DataFrame(sector_performance).T
        print("🏭 Sector analysis completed")

    def create_performance_dashboard(self):
        """Create comprehensive performance dashboard"""
        if 'metrics' not in self.analysis_results:
            print("❌ No metrics data available. Run calculate_key_metrics() first.")
            return

        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Stock Performance (Total Return %)', 
                          'Risk-Return Profile',
                          'Price Volatility Comparison', 
                          'Sharpe Ratio Ranking'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )

        metrics_df = self.analysis_results['metrics']

        # 1. Total Return Bar Chart
        fig.add_trace(go.Bar(
            x=metrics_df['Company'],
            y=metrics_df['Total_Return_%'],
            name='Total Return %',
            marker_color='lightblue',
            text=metrics_df['Total_Return_%'],
            textposition='auto',
        ), row=1, col=1)

        # 2. Risk-Return Scatter
        fig.add_trace(go.Scatter(
            x=metrics_df['Volatility_%'],
            y=metrics_df['Annualized_Return_%'],
            mode='markers+text',
            text=metrics_df['Company'].str[:10],  # Shortened names
            textposition="top center",
            marker=dict(size=10, color='red'),
            name='Risk-Return Profile'
        ), row=1, col=2)

        # 3. Volatility Comparison
        fig.add_trace(go.Bar(
            x=metrics_df['Company'],
            y=metrics_df['Volatility_%'],
            name='Volatility %',
            marker_color='orange',
            text=metrics_df['Volatility_%'],
            textposition='auto',
        ), row=2, col=1)

        # 4. Sharpe Ratio
        fig.add_trace(go.Bar(
            x=metrics_df['Company'],
            y=metrics_df['Sharpe_Ratio'],
            name='Sharpe Ratio',
            marker_color='green',
            text=metrics_df['Sharpe_Ratio'],
            textposition='auto',
        ), row=2, col=2)

        fig.update_layout(
            title_text="Indian Stock Market Performance Dashboard",
            showlegend=False,
            height=800,
            width=1200
        )

        # Rotate x-axis labels for better readability
        fig.update_xaxes(tickangle=45)

        return fig

    def create_correlation_heatmap(self):
        """Create correlation heatmap visualization"""
        if 'correlations' not in self.analysis_results:
            print("❌ No correlation data available. Run analyze_correlations() first.")
            return

        fig = go.Figure(data=go.Heatmap(
            z=self.analysis_results['correlations'].values,
            x=self.analysis_results['correlations'].columns,
            y=self.analysis_results['correlations'].index,
            colorscale='RdYlBu_r',
            text=np.round(self.analysis_results['correlations'].values, 2),
            texttemplate="%{text}",
            textfont={"size": 10},
        ))

        fig.update_layout(
            title="Stock Correlation Matrix - Indian Market",
            width=800,
            height=600
        )

        return fig

    def generate_insights(self):
        """Generate key insights from the analysis"""
        insights = []

        if 'metrics' in self.analysis_results:
            metrics_df = self.analysis_results['metrics']

            # Best performer
            best_stock = metrics_df.loc[metrics_df['Total_Return_%'].idxmax()]
            insights.append(f"🏆 Best Performer: {best_stock['Company']} with {best_stock['Total_Return_%']}% total return")

            # Highest Sharpe ratio
            best_sharpe = metrics_df.loc[metrics_df['Sharpe_Ratio'].idxmax()]
            insights.append(f"📊 Best Risk-Adjusted Return: {best_sharpe['Company']} (Sharpe: {best_sharpe['Sharpe_Ratio']})")

            # Most volatile
            most_volatile = metrics_df.loc[metrics_df['Volatility_%'].idxmax()]
            insights.append(f"⚡ Most Volatile: {most_volatile['Company']} with {most_volatile['Volatility_%']}% annualized volatility")

            # Least volatile
            least_volatile = metrics_df.loc[metrics_df['Volatility_%'].idxmin()]
            insights.append(f"🛡️ Most Stable: {least_volatile['Company']} with {least_volatile['Volatility_%']}% annualized volatility")

        if 'sectors' in self.analysis_results:
            sectors_df = self.analysis_results['sectors']
            best_sector = sectors_df.loc[sectors_df['Avg_Return_%'].idxmax()]
            insights.append(f"🏭 Best Performing Sector: {best_sector.name} with {best_sector['Avg_Return_%']}% average return")

        return insights

    def export_results(self, filename_prefix="indian_stocks_analysis"):
        """Export analysis results to CSV files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if 'metrics' in self.analysis_results:
            metrics_file = f"{filename_prefix}_metrics_{timestamp}.csv"
            self.analysis_results['metrics'].to_csv(metrics_file)
            print(f"📊 Metrics exported to: {metrics_file}")

        if 'correlations' in self.analysis_results:
            corr_file = f"{filename_prefix}_correlations_{timestamp}.csv"
            self.analysis_results['correlations'].to_csv(corr_file)
            print(f"🔗 Correlations exported to: {corr_file}")

        if 'sectors' in self.analysis_results:
            sector_file = f"{filename_prefix}_sectors_{timestamp}.csv"
            self.analysis_results['sectors'].to_csv(sector_file)
            print(f"🏭 Sector analysis exported to: {sector_file}")

    def run_complete_analysis(self):
        """Run the complete analysis pipeline"""
        print("🚀 Starting Complete Indian Stock Market Analysis")
        print("="*60)

        # Step 1: Fetch data
        self.fetch_data(period="2y")

        # Step 2: Calculate metrics
        self.calculate_key_metrics()

        # Step 3: Analyze correlations
        self.analyze_correlations()

        # Step 4: Sector analysis
        self.sector_analysis()

        # Step 5: Generate insights
        insights = self.generate_insights()

        print("\n📈 KEY INSIGHTS:")
        print("="*40)
        for insight in insights:
            print(insight)

        print("\n✅ Analysis completed successfully!")

        return {
            'metrics': self.analysis_results.get('metrics'),
            'correlations': self.analysis_results.get('correlations'),
            'sectors': self.analysis_results.get('sectors'),
            'insights': insights
        }

# Example usage and demonstration
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = IndianStockAnalyzer()

    # Run complete analysis
    results = analyzer.run_complete_analysis()

    # Display key results
    if 'metrics' in results and results['metrics'] is not None:
        print("\n" + "="*60)
        print("📊 STOCK PERFORMANCE SUMMARY:")
        print("="*60)
        print(results['metrics'][['Company', 'Total_Return_%', 'Volatility_%', 'Sharpe_Ratio']].head())

    # Export results
    analyzer.export_results()

    print("\n🎯 Analysis files saved! Ready to upload to GitHub.")
    print("\nNext steps:")
    print("1. Create visualizations using the dashboard methods")
    print("2. Add this code to your GitHub repository")  
    print("3. Include detailed README with insights and methodology")
    print("4. Add requirements.txt with dependencies")
