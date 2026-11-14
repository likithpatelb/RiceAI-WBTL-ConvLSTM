import API_BASE_URL from './api';
import React, { useState, useEffect, Component } from 'react';
import Navbar from './components/Navbar';
import Dashboard from './pages/Dashboard';
import PredictYield from './pages/PredictYield';
import ModelInsights from './pages/ModelInsights';
import History from './pages/History';

class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }
  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }
  componentDidCatch(error, errorInfo) {
    console.error('UI Error caught by boundary:', error, errorInfo);
  }
  render() {
    if (this.state.hasError) {
      return (
        <div style={{ padding: '40px', color: '#fff', textAlign: 'center', background: '#080c0a', minHeight: '100vh' }}>
          <h2>Something went wrong loading the view</h2>
          <p style={{ color: '#f87171', marginTop: '8px' }}>{this.state.error?.toString()}</p>
          <button 
            onClick={() => { this.setState({ hasError: false }); window.location.reload(); }} 
            className="btn btn-primary"
            style={{ marginTop: '20px' }}
          >
            Reload Page
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

export default function App() {
  const [activePage, setActivePage] = useState('dashboard');
  const [serverStatus, setServerStatus] = useState(false);
  const [bsoaData, setBsoaData] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [recentPredictions, setRecentPredictions] = useState([]);
  const [lastPrediction, setLastPrediction] = useState(null);

  useEffect(() => {
    const checkHealth = async () => {
      try {
        const res = await fetch(`${API_BASE_URL}/api/health`);
        if (res.ok) setServerStatus(true);
      } catch (err) {
        setServerStatus(false);
      }
    };

    const loadBsoa = async () => {
      try {
        const res = await fetch(`${API_BASE_URL}/api/bsoa-selection`);
        if (res.ok) {
          const data = await res.json();
          setBsoaData(data);
        }
      } catch (err) {
        console.error('Failed to load BSOA data', err);
      }
    };

    const loadModelInfo = async () => {
      try {
        const res = await fetch(`${API_BASE_URL}/api/model-info`);
        if (res.ok) {
          const data = await res.json();
          setModelInfo(data);
        }
      } catch (err) {
        console.error('Failed to load model info', err);
      }
    };

    const loadRecentHistory = async () => {
      try {
        const res = await fetch(`${API_BASE_URL}/api/history?limit=10`);
        if (res.ok) {
          const data = await res.json();
          setRecentPredictions(Array.isArray(data) ? data : []);
        }
      } catch (err) {
        console.error('Failed to load history', err);
      }
    };

    checkHealth();
    loadBsoa();
    loadModelInfo();
    loadRecentHistory();

    const interval = setInterval(checkHealth, 15000);
    return () => clearInterval(interval);
  }, []);

  const handlePredictionSuccess = (predResult) => {
    setLastPrediction(predResult);
    fetch(`${API_BASE_URL}/api/history?limit=10`)
      .then(res => res.json())
      .then(data => setRecentPredictions(data))
      .catch(console.error);
  };

  return (
    <ErrorBoundary>
      <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column', background: 'var(--bg-main)' }}>
        <Navbar 
          activePage={activePage} 
          setActivePage={setActivePage} 
          serverStatus={serverStatus} 
        />

        <main style={{ flex: 1 }}>
          {activePage === 'dashboard' && (
            <Dashboard 
              setActivePage={setActivePage} 
              modelInfo={modelInfo}
              bsoaData={bsoaData}
              recentPredictions={recentPredictions} 
            />
          )}

          {activePage === 'predict' && (
            <PredictYield 
              setActivePage={setActivePage} 
              setLastPrediction={handlePredictionSuccess} 
              bsoaData={bsoaData} 
              modelInfo={modelInfo}
            />
          )}

          {activePage === 'model-intelligence' && (
            <ModelInsights 
              modelInfo={modelInfo} 
              bsoaData={bsoaData} 
            />
          )}

          {activePage === 'history' && (
            <History 
              setActivePage={setActivePage} 
              setLastPrediction={setLastPrediction} 
            />
          )}
        </main>

        {/* Research Platform Footer */}
        <footer className="footer-entrance" style={{
          borderTop: '1px solid var(--border-subtle)',
          padding: '18px 24px',
          textAlign: 'center',
          fontSize: '12px',
          color: 'var(--text-dim)',
          background: 'rgba(8, 12, 10, 0.95)'
        }}>
          <div style={{ maxWidth: '1240px', margin: '0 auto', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
            <div>
              <strong style={{ color: 'var(--text-secondary)' }}>RiceAI Platform</strong> • Spatio-Temporal Rice Yield Prediction Engine
            </div>
            <div>
              WBTL-ConvLSTM Architecture • SA-BSOA Feature Optimization • SHAP Explainability
            </div>
          </div>
        </footer>
      </div>
    </ErrorBoundary>
  );
}
