
# ColdChain Guardian
### Autonomous Multi-Agent Vaccine Cold-Chain Risk Investigator

## Overview
ColdChain Guardian is an AI-powered application that analyzes historical vaccine cold-chain data to identify temperature excursions, investigate potential risks, identify affected batches, and recommend recovery actions.

## Features
- Sensor data monitoring
- Temperature anomaly detection using Isolation Forest
- Root cause investigation
- Batch impact analysis
- AI-generated recovery recommendations
- Multi-agent workflow using LangGraph
- Interactive Streamlit dashboard
- Optional Gemini AI investigation reports
- Analytics and CSV report downloads

## Technology Stack
- Python
- Streamlit
- Pandas
- Scikit-learn
- LangGraph
- Google Gemini API
- Plotly

## Dataset
The project uses a historical vaccine cold-chain dataset containing 26,674 records across 30 batches.

## Installation

1. Clone the repository:
   git clone YOUR_REPOSITORY_URL

2. Open the project folder:
   cd ColdChainGuardian

3. Install dependencies:
   pip install -r requirements.txt

4. Create a `.env` file and add your Gemini API key:
   GEMINI_API_KEY=your_api_key_here

5. Run the application:
   python -m streamlit run app.py

## Note
This project uses historical dataset records and does not connect to live sensors or GPS. Its recommendations are for investigation support and require qualified human review.
