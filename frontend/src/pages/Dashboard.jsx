import React from 'react';
import { 
  Sparkles, 
  ArrowRight, 
  Cpu
} from 'lucide-react';

export default function Dashboard({ setActivePage }) {
  return (
    <div className="container-xl dashboard-entrance">
      {/* Clean Landing Hero Layout */}
      <div className="card card-featured hero-entrance" style={{ padding: '36px 40px', marginBottom: '28px' }}>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '36px', alignItems: 'center' }}>
          
          {/* Hero Text Left */}
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '12px' }}>
              <span className="badge badge-emerald">Precision Agriculture Platform</span>
              <span className="badge badge-cyan">Tamil Nadu Regional Study</span>
            </div>

            <h1 style={{ fontSize: '32px', fontWeight: 800, color: 'var(--forest-primary)', letterSpacing: '-0.025em', lineHeight: 1.2 }}>
              RiceAI: Precision Rice Yield Intelligence
            </h1>

            <p style={{ fontSize: '14px', color: 'var(--text-secondary)', marginTop: '12px', lineHeight: 1.65 }}>
              Predict rice yield using multi-band satellite observations (Google Earth Engine), localized agricultural parameters, Self-Adaptive BSOA feature selection, and the WBTL-ConvLSTM spatio-temporal deep learning model.
            </p>

            <div style={{ marginTop: '24px' }}>
              <button 
                onClick={() => setActivePage('predict')}
                className="btn btn-primary"
                style={{ fontSize: '14px', padding: '12px 24px', borderRadius: '8px' }}
              >
                <Sparkles style={{ width: '16px', height: '16px' }} />
                Start Yield Prediction
                <ArrowRight style={{ width: '16px', height: '16px' }} />
              </button>
            </div>
          </div>

          {/* Integrated Rice Agriculture Image Right */}
          <div className="hero-img-entrance" style={{ position: 'relative' }}>
            <img 
              src="/rice_paddy_hero.jpg" 
              alt="Rice Paddy Field Landscape in Tamil Nadu" 
              style={{
                width: '100%',
                height: '240px',
                objectFit: 'cover',
                borderRadius: '10px',
                border: '1px solid var(--border-subtle)',
                boxShadow: '0 4px 12px rgba(0,0,0,0.08)'
              }}
            />
            <div style={{
              position: 'absolute',
              bottom: '12px',
              left: '12px',
              background: 'rgba(255, 255, 255, 0.92)',
              backdropFilter: 'blur(8px)',
              padding: '6px 12px',
              borderRadius: '6px',
              fontSize: '11px',
              fontWeight: 600,
              color: 'var(--forest-primary)',
              boxShadow: '0 2px 6px rgba(0,0,0,0.1)'
            }}>
              🌾 Tamil Nadu Rice Cultivation
            </div>
          </div>

        </div>
      </div>

      {/* Centered Model Framework Card with Staggered Entrance Animation */}
      <div style={{ display: 'flex', justifyContent: 'center' }}>
        <div 
          className="card card-hover framework-entrance" 
          style={{ 
            maxWidth: '480px', 
            width: '100%', 
            padding: '24px 28px'
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '8px' }}>
            <span style={{ fontSize: '11px', fontWeight: 700, color: 'var(--text-muted)', letterSpacing: '0.04em' }}>MODEL FRAMEWORK</span>
            <Cpu style={{ width: '18px', height: '18px', color: 'var(--forest-primary)' }} />
          </div>
          <div style={{ fontSize: '20px', fontWeight: 800, color: 'var(--forest-primary)', marginTop: '4px' }}>
            WBTL-ConvLSTM
          </div>
          <div style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '4px' }}>
            Two-branch late fusion architecture
          </div>
        </div>
      </div>
    </div>
  );
}
